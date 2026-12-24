/* Live remote control over TCP (127.0.0.1 only). See control.h for the threading.
 *
 * Protocol: one command per line (LF or CRLF), exactly one reply line per non-empty command line,
 * "ok ..." or "err <message>". Empty lines are ignored. Commands:
 *   help                          the command list
 *   status                        ok running card=vga|g400 width=W height=H [pointer=X,Y]
 *   screenshot FILE.png           ok FILE.png WxH   (whichever card is displayed; path may have spaces)
 *   key SPEC [tap|down|up]        SPEC = key names joined by '+', e.g. a, enter, alt+w, ctrl+shift+f1
 *                                 (names in keys.h; alt = command = the BeOS Command key, option = win).
 *                                 tap (default) presses them in order and releases in reverse order.
 *   type TEXT                     types the rest of the line (\n Enter, \t Tab, \\ backslash)
 *   mouse DX DY                   relative motion in mouse counts (BeOS accelerates it); +y is down
 *   button left|right|middle down|up
 *   click [left|right|middle] [N] N clicks (2 = double click)
 *   moveto X Y                    absolute pointer position in screen pixels: ok X Y with where the
 *                                 pointer ended up, measured; "ok X Y approx" when it can't be measured
 *   pointer                       ok X Y: the pointer position (hardware cursor only)
 *   quit                          ok bye, then beemu exits as if its window were closed
 *
 * moveto: with the G400 the guest's pointer is the DAC's hardware cursor, whose position the
 * emulator can read. The register holds where the cursor *image* goes, not the pointer's hot spot,
 * so the first moveto pushes the pointer into the top-left corner (there it sits at 0,0, and the
 * image's offset is minus the hot spot) and remembers the hot spot. Every moveto then works in a
 * closed loop from where the pointer is, both axes at once: send a packet sized for the remaining
 * distance, wait until the cursor has moved and settled, measure, repeat. BeOS's acceleration
 * doesn't need to be known exactly. The hot spot is the one of the cursor shown in the corner (the
 * hand); over a text view (I-beam) the pointer lands a few pixels off. Without a
 * hardware cursor (VESA: BeOS draws the pointer into the framebuffer itself) there is nothing to
 * measure, so it falls back to the --script method: corner, then 1-count packets of ~1.92 px each.
 */
#include "control.h"
#include "keys.h"
#include "png.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <ctype.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>

#define LINE_MAX_LEN 4096
#define REPLY_MAX    1024
#define MAX_CLIENTS  8
#define MS           1000000ull
#define GAIN_BUCKETS 7            // packet sizes 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64-100
#define PACKET_GAP   (100 * MS) // least time between closed-loop packets (see counts_for)

typedef struct request {
    char line[LINE_MAX_LEN];
    char reply[REPLY_MAX];
    bool done;
    struct request *next;
} request_t;

enum { ST_KEY, ST_MOUSE, ST_MOVETO };
typedef struct {
    uint8_t  kind;
    bool     down;
    int      hid;
    int      dx, dy;
    uint8_t  buttons;
    uint32_t wait_ms;      // after this step
} step_t;

typedef struct {
    int  tx, ty;           // target pointer position
    int  phase;            // 0 corner, 1 settle at the corner, 2 closed loop, 4 open loop x, 5 open loop y
    int  n;                // packets left (corner, open loop)
    bool waiting;          // a packet is out: wait for the cursor to move and settle
    int  last_x, last_y;
    uint64_t sent_at, changed_at;
    int  iters, stuck;     // stuck: packets in a row that didn't move the cursor (at an edge)
    struct { bool done; int flips, last_sign, sent, from; } ax[2];   // sent: last packet, from: position then
} moveto_t;

struct control {
    int listen_fd, port;
    pthread_t accept_thread;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    bool stopping;
    request_t *head, *tail;
    struct { int fd; pthread_t th; bool used; } clients[MAX_CLIENTS];

    // Emulation thread only.
    request_t *cur;
    step_t *steps;
    int n_steps, cap_steps, pos;
    uint64_t due;
    uint8_t buttons;
    bool quit;
    int hot_x, hot_y;      // pointer hot spot inside the cursor image, learned in the corner
    bool hot_known;
    double gain[GAIN_BUCKETS];   // most pixels per count seen for packets of 1, 2-3, 4-7, ... counts (0 = not yet)
    bool trace;            // BEEMU_TRACE_CONTROL=1: commands, replies and moveto's steps on stderr
    moveto_t mv;
    char done_reply[REPLY_MAX];
};

/* ---- client side (socket threads) ---- */

static bool send_all(int fd, const char *s, size_t n)
{
    while (n) {
        ssize_t k = send(fd, s, n, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        s += k; n -= (size_t)k;
    }
    return true;
}

// Queue a line and wait for its reply (or shutdown).
static void submit(control_t *c, request_t *r)
{
    pthread_mutex_lock(&c->mu);
    if (c->stopping) {
        snprintf(r->reply, sizeof r->reply, "err shutting down");
        r->done = true;
    } else {
        r->next = NULL;
        if (c->tail) c->tail->next = r; else c->head = r;
        c->tail = r;
        while (!r->done) pthread_cond_wait(&c->cv, &c->mu);
    }
    pthread_mutex_unlock(&c->mu);
}

typedef struct { control_t *c; int slot; } client_arg_t;

static void *client_main(void *arg)
{
    control_t *c = ((client_arg_t *)arg)->c;
    int slot = ((client_arg_t *)arg)->slot;
    free(arg);
    int fd = c->clients[slot].fd;
    static const size_t BUF = LINE_MAX_LEN + 2;
    char *buf = malloc(BUF);
    request_t *r = malloc(sizeof *r);
    size_t have = 0;
    bool overlong = false;
    while (buf && r) {
        pthread_mutex_lock(&c->mu);
        bool stop = c->stopping;
        pthread_mutex_unlock(&c->mu);
        if (stop) break;
        struct pollfd p = { fd, POLLIN, 0 };
        int pr = poll(&p, 1, 100);
        if (pr < 0 && errno != EINTR) break;
        if (pr <= 0) continue;
        ssize_t k = recv(fd, buf + have, BUF - have, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) break;
        have += (size_t)k;
        for (;;) {
            char *nl = memchr(buf, '\n', have);
            if (!nl) {
                if (have == BUF) { overlong = true; have = 0; }    // drop until the next newline
                break;
            }
            size_t len = (size_t)(nl - buf);
            bool skip = overlong;
            overlong = false;
            if (len && buf[len - 1] == '\r') len--;
            if (skip || len >= sizeof r->line) {
                snprintf(r->reply, sizeof r->reply, "err line too long");
            } else {
                memcpy(r->line, buf, len);
                r->line[len] = 0;
            }
            memmove(buf, nl + 1, have - (size_t)(nl + 1 - buf));
            have -= (size_t)(nl + 1 - buf);
            if (!skip && len < sizeof r->line) {
                const char *s = r->line;
                while (*s == ' ' || *s == '\t') s++;
                if (!*s) continue;
                r->done = false;
                submit(c, r);
            }
            size_t n = strlen(r->reply);
            r->reply[n] = '\n';
            if (!send_all(fd, r->reply, n + 1)) goto out;
        }
    }
out:
    free(buf);
    free(r);
    pthread_mutex_lock(&c->mu);
    close(fd);
    c->clients[slot].fd = -1;                       // the accept thread joins it and reuses the slot
    pthread_mutex_unlock(&c->mu);
    return NULL;
}

static void *accept_main(void *arg)
{
    control_t *c = arg;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        bool stop = c->stopping;
        pthread_mutex_unlock(&c->mu);
        if (stop) break;
        struct pollfd p = { c->listen_fd, POLLIN, 0 };
        if (poll(&p, 1, 100) <= 0) continue;
        int fd = accept(c->listen_fd, NULL, NULL);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        pthread_mutex_lock(&c->mu);
        int slot = -1;
        for (int i = 0; i < MAX_CLIENTS; i++) {
            // Reap finished clients' slots lazily: a slot is free once its thread has been joined.
            if (c->clients[i].used && c->clients[i].fd < 0) {
                pthread_join(c->clients[i].th, NULL);
                c->clients[i].used = false;
            }
            if (!c->clients[i].used && slot < 0) slot = i;
        }
        client_arg_t *a = slot >= 0 ? malloc(sizeof *a) : NULL;
        if (a) {
            a->c = c; a->slot = slot;
            c->clients[slot].fd = fd;
            c->clients[slot].used = true;
            if (pthread_create(&c->clients[slot].th, NULL, client_main, a)) {
                c->clients[slot].used = false;
                free(a);
                a = NULL;
            }
        }
        pthread_mutex_unlock(&c->mu);
        if (!a) {
            send_all(fd, "err too many clients\n", 21);
            close(fd);
        }
    }
    return NULL;
}

control_t *control_create(int port, char *err, size_t errlen)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { snprintf(err, errlen, "control socket: %s", strerror(errno)); return NULL; }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = { .sin_len = sizeof a, .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (port < 0 || port > 65535 || bind(fd, (struct sockaddr *)&a, sizeof a) < 0 || listen(fd, 4) < 0) {
        snprintf(err, errlen, "control port 127.0.0.1:%d: %s", port, port < 0 || port > 65535 ? "bad port" : strerror(errno));
        close(fd);
        return NULL;
    }
    socklen_t al = sizeof a;
    getsockname(fd, (struct sockaddr *)&a, &al);
    control_t *c = calloc(1, sizeof *c);
    if (!c) { close(fd); snprintf(err, errlen, "out of memory"); return NULL; }
    c->listen_fd = fd;
    c->port = ntohs(a.sin_port);
    c->due = UINT64_MAX;
    c->trace = getenv("BEEMU_TRACE_CONTROL") != NULL;
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    for (int i = 0; i < MAX_CLIENTS; i++) c->clients[i].fd = -1;
    if (pthread_create(&c->accept_thread, NULL, accept_main, c)) {
        snprintf(err, errlen, "control: cannot start a thread");
        close(fd);
        free(c);
        return NULL;
    }
    return c;
}

int  control_port(const control_t *c) { return c->port; }
bool control_quit_requested(const control_t *c) { return c->quit; }
uint8_t control_buttons(const control_t *c) { return c->buttons; }

void control_destroy(control_t *c)
{
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    c->stopping = true;
    for (request_t *r = c->head; r; r = r->next) { snprintf(r->reply, sizeof r->reply, "err shutting down"); r->done = true; }
    if (c->cur) { snprintf(c->cur->reply, sizeof c->cur->reply, "err shutting down"); c->cur->done = true; }
    c->head = c->tail = NULL;
    c->cur = NULL;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    pthread_join(c->accept_thread, NULL);
    for (int i = 0; i < MAX_CLIENTS; i++)
        if (c->clients[i].used) {
            pthread_join(c->clients[i].th, NULL);       // they notice `stopping` within 100 ms
            if (c->clients[i].fd >= 0) close(c->clients[i].fd);
        }
    close(c->listen_fd);
    pthread_mutex_destroy(&c->mu);
    pthread_cond_destroy(&c->cv);
    free(c->steps);
    free(c);
}

/* ---- commands (emulation thread) ---- */

static void add(control_t *c, step_t s)
{
    if (c->n_steps == c->cap_steps) {
        int cap = c->cap_steps ? c->cap_steps * 2 : 64;
        step_t *n = realloc(c->steps, (size_t)cap * sizeof *n);
        if (!n) return;
        c->steps = n;
        c->cap_steps = cap;
    }
    c->steps[c->n_steps++] = s;
}

static void add_key(control_t *c, int hid, bool down, uint32_t wait_ms)
{
    add(c, (step_t){ .kind = ST_KEY, .hid = hid, .down = down, .wait_ms = wait_ms });
}

static void add_mouse(control_t *c, int dx, int dy, uint32_t wait_ms)
{
    add(c, (step_t){ .kind = ST_MOUSE, .dx = dx, .dy = dy, .buttons = c->buttons, .wait_ms = wait_ms });
}

// The same timing as --script's tap: Shift 20 ms ahead, key held 50 ms, 50 ms after.
static void add_tap(control_t *c, int hid, bool shift)
{
    if (shift) add_key(c, 0xE1, true, 20);
    add_key(c, hid, true, 50);
    add_key(c, hid, false, shift ? 20 : 50);
    if (shift) add_key(c, 0xE1, false, 50);
}

static int button_bit(const char *s)
{
    return !strcasecmp(s, "left") ? 1 : !strcasecmp(s, "right") ? 2 : !strcasecmp(s, "middle") ? 4 : 0;
}

static const char HELP[] =
    "ok commands: status | screenshot FILE.png | key NAME[+NAME...] [tap|down|up] | type TEXT | "
    "mouse DX DY | button left|right|middle down|up | click [left|right|middle] [N] | moveto X Y | "
    "pointer | quit";

static bool pointer_pos(control_t *c, const control_target_t *t, int *x, int *y)
{
    if (!t->cursor || !t->cursor(t->opaque, x, y)) return false;
    *x += c->hot_x;
    *y += c->hot_y;
    return true;
}

// Parse a command. Returns true when it was answered at once (reply in c->done_reply); otherwise
// steps were queued and done_reply holds the reply to send when they have run.
static bool parse(control_t *c, const control_target_t *t, const char *line)
{
    char *reply = c->done_reply;
    size_t rl = sizeof c->done_reply;
    while (*line == ' ' || *line == '\t') line++;
    char cmd[32] = "";
    int used = 0;
    sscanf(line, "%31s %n", cmd, &used);
    const char *arg = line + used;
    snprintf(reply, rl, "ok");

    if (!strcasecmp(cmd, "help")) { snprintf(reply, rl, "%s", HELP); return true; }
    if (!strcasecmp(cmd, "quit")) { snprintf(reply, rl, "ok bye"); c->quit = true; return true; }
    if (!strcasecmp(cmd, "status")) {
        int w = 0, h = 0, x, y;
        t->frame(t->opaque, &w, &h);
        int n = snprintf(reply, rl, "ok running card=%s width=%d height=%d", t->card(t->opaque), w, h);
        if (pointer_pos(c, t, &x, &y)) snprintf(reply + n, rl - (size_t)n, " pointer=%d,%d", x, y);
        return true;
    }
    if (!strcasecmp(cmd, "pointer")) {
        int x, y;
        if (pointer_pos(c, t, &x, &y)) snprintf(reply, rl, "ok %d %d", x, y);
        else snprintf(reply, rl, "err no hardware cursor (only the G400 has one; VESA guests draw their own)");
        return true;
    }
    if (!strcasecmp(cmd, "screenshot")) {
        char path[LINE_MAX_LEN];
        snprintf(path, sizeof path, "%s", arg);
        size_t n = strlen(path);
        while (n && (path[n - 1] == ' ' || path[n - 1] == '\t')) path[--n] = 0;
        int w, h;
        const uint32_t *fb = n ? t->frame(t->opaque, &w, &h) : NULL;
        if (!n) snprintf(reply, rl, "err usage: screenshot FILE.png");
        else if (!fb) snprintf(reply, rl, "err no frame to save");
        else if (!png_write_xrgb(path, fb, w, h)) snprintf(reply, rl, "err cannot write %s: %s", path, strerror(errno));
        else snprintf(reply, rl, "ok %s %dx%d", path, w, h);
        return true;
    }
    if (!strcasecmp(cmd, "key")) {
        char spec[256] = "", mode[16] = "tap", extra[8] = "";
        int k = sscanf(arg, "%255s %15s %7s", spec, mode, extra);
        if (k < 1 || k > 2) { snprintf(reply, rl, "err usage: key NAME[+NAME...] [tap|down|up]"); return true; }
        int hids[8], n = 0;
        for (char *p = spec; *p && n < 8; ) {
            char *e = strchr(p + 1, '+');
            char name[64];
            size_t len = e ? (size_t)(e - p) : strlen(p);
            if (len >= sizeof name) len = sizeof name - 1;
            memcpy(name, p, len);
            name[len] = 0;
            int hid = key_hid_by_name(name);
            if (hid < 0) { snprintf(reply, rl, "err unknown key '%s'", name); return true; }
            hids[n++] = hid;
            p = e ? e + 1 : p + len;
        }
        if (!n) { snprintf(reply, rl, "err usage: key NAME[+NAME...] [tap|down|up]"); return true; }
        if (!strcasecmp(mode, "down")) for (int i = 0; i < n; i++) add_key(c, hids[i], true, 20);
        else if (!strcasecmp(mode, "up")) for (int i = n - 1; i >= 0; i--) add_key(c, hids[i], false, 20);
        else if (!strcasecmp(mode, "tap")) {
            for (int i = 0; i < n; i++) add_key(c, hids[i], true, i == n - 1 ? 50 : 20);
            for (int i = n - 1; i >= 0; i--) add_key(c, hids[i], false, i ? 20 : 50);
        } else { snprintf(reply, rl, "err key mode must be tap, down or up"); return true; }
        return false;
    }
    if (!strcasecmp(cmd, "type")) {
        int count = 0;
        for (const char *p = arg; *p; p++) {
            char ch = *p;
            if (ch == '\\' && p[1]) { ch = p[1] == 'n' ? '\n' : p[1] == 't' ? '\t' : p[1]; p++; }
            bool sh;
            int hid = key_hid_for_char(ch, &sh);
            if (hid < 0) { c->n_steps = 0; snprintf(reply, rl, "err cannot type '%c' (US keyboard, ASCII only)", ch); return true; }
            add_tap(c, hid, sh);
            count++;
        }
        snprintf(reply, rl, "ok %d", count);
        return count == 0;
    }
    if (!strcasecmp(cmd, "mouse")) {
        int dx, dy;
        char extra[8];
        if (sscanf(arg, "%d %d %7s", &dx, &dy, extra) != 2) { snprintf(reply, rl, "err usage: mouse DX DY"); return true; }
        // Large moves go out as several packets, like a real mouse (and like --script).
        do {
            int sx = dx > 100 ? 100 : dx < -100 ? -100 : dx, sy = dy > 100 ? 100 : dy < -100 ? -100 : dy;
            add_mouse(c, sx, sy, 10);
            dx -= sx; dy -= sy;
        } while (dx || dy);
        return false;
    }
    if (!strcasecmp(cmd, "button")) {
        char which[16] = "", state[16] = "";
        int bit = 0;
        if (sscanf(arg, "%15s %15s", which, state) != 2 || !(bit = button_bit(which)) ||
            (strcasecmp(state, "down") && strcasecmp(state, "up"))) {
            snprintf(reply, rl, "err usage: button left|right|middle down|up");
            return true;
        }
        if (!strcasecmp(state, "down")) c->buttons |= (uint8_t)bit; else c->buttons &= (uint8_t)~bit;
        add_mouse(c, 0, 0, 50);
        return false;
    }
    if (!strcasecmp(cmd, "click")) {
        char which[16] = "left";
        int count = 1, bit;
        if (isdigit((unsigned char)*arg)) sscanf(arg, "%d", &count);      // click N
        else sscanf(arg, "%15s %d", which, &count);
        if (!(bit = button_bit(which)) || count < 1 || count > 10) {
            snprintf(reply, rl, "err usage: click [left|right|middle] [COUNT]");
            return true;
        }
        uint8_t up = c->buttons;
        for (int i = 0; i < count; i++) {
            c->buttons = (uint8_t)(up | bit);
            add_mouse(c, 0, 0, 80);
            c->buttons = up;
            add_mouse(c, 0, 0, 50);
        }
        return false;
    }
    if (!strcasecmp(cmd, "moveto")) {
        int x, y;
        char extra[8];
        if (sscanf(arg, "%d %d %7s", &x, &y, extra) != 2 || x < 0 || y < 0 || x > 8192 || y > 8192) {
            snprintf(reply, rl, "err usage: moveto X Y");
            return true;
        }
        memset(&c->mv, 0, sizeof c->mv);
        c->mv.tx = x; c->mv.ty = y;
        // The first time (or without a hardware cursor) via the top-left corner; after that straight
        // from where the pointer is, so it doesn't sweep across menus on the way.
        int cx, cy;
        bool hw = t->cursor && t->cursor(t->opaque, &cx, &cy);
        // BeOS hides the pointer while keys are typed: then nudge it back into view first.
        c->mv.phase = c->hot_known ? (hw ? 2 : 6) : 0;
        c->mv.n = 20;
        add(c, (step_t){ .kind = ST_MOVETO });
        return false;
    }
    snprintf(reply, rl, "err unknown command '%s' (try help)", cmd);
    return true;
}

static int bucket(int d)
{
    int b = 0;
    for (d = abs(d); d > 1 && b < GAIN_BUCKETS - 1; d >>= 1) b++;
    return b;
}

// Packet size for `dist` pixels, from the most px per count each packet size has done so far.
// BeOS's input_server accelerates by pointer speed: counts over the time since the previous move
// event (and over both axes together), so quick packets move several times as far as the same
// packet after a pause (Dano: 50 counts moved 55 px, the next 64 counts 301 px, a 44-count packet
// 456 px; aimed with the gain of the one before, they overshot, swept the pointer out of an open
// submenu and BeOS closed it). So packets go out at least PACKET_GAP apart, which keeps the boost
// small and repeatable, and each size is aimed with the most it has ever done, at 85% of the way.
// Per size because bigger packets gain more per count (the boost grows with speed): a size never
// measured borrows the nearest bigger size's gain, which overestimates (safe), or, beyond the
// biggest measured, that one's gain scaled up with the size. Before any measurement, R5's default
// curve (~1.03 x (1 + 0.86 |d|) px per count) is assumed: steep, so the first packets are small.
// Erring short costs a packet; overshooting can hover or click the wrong thing.
static int counts_for(control_t *c, int dist)
{
    int best = 1;
    for (int d = 2; d <= 100; d++) {
        int b = bucket(d), k;
        double g = 0;
        for (k = b; k < GAIN_BUCKETS && c->gain[k] <= 0; k++) {}
        if (k < GAIN_BUCKETS) g = c->gain[k];
        else {
            for (k = b - 1; k >= 0 && c->gain[k] <= 0; k--) {}
            if (k >= 0) g = c->gain[k] * (double)d / (double)(1 << (k + 1));   // vs the bucket's top size
            else g = 1.03 * (1 + 0.86 * d);
        }
        if (d * g <= 0.85 * dist) best = d; else break;
    }
    return best;
}

// One moveto step; returns true when finished (reply in done_reply).
static bool moveto_step(control_t *c, const control_target_t *t, uint64_t now)
{
    moveto_t *v = &c->mv;
    int x, y;
    bool hw = t->cursor && t->cursor(t->opaque, &x, &y);
    switch (v->phase) {
    case 0:                                         // slam into the top-left corner
        t->mouse(t->opaque, -100, -100, c->buttons);
        c->due = now + 5 * MS;
        if (--v->n <= 0) { v->phase = 1; c->due = now + 80 * MS; }
        return false;
    case 1:
        if (hw && (x != v->last_x || y != v->last_y || !v->iters) && ++v->iters < 30) {
            v->last_x = x; v->last_y = y;           // still moving (or first look): wait for it to settle
            c->due = now + 30 * MS;
            return false;
        }
        v->iters = 0;
        if (hw) {                                   // at (0,0): the image sits at minus the hot spot
            c->hot_x = x < 0 ? -x : 0; c->hot_y = y < 0 ? -y : 0;
            c->hot_known = true;
            if (c->trace) fprintf(stderr, "beemu: control: cursor hot spot %d,%d\n", c->hot_x, c->hot_y);
            v->last_x = x; v->last_y = y;
            v->phase = 2;
        } else {
            v->phase = 4;
            v->n = (int)(v->tx / 1.92 + 0.5);
        }
        c->due = now;
        return false;
    case 6:                                         // pointer hidden by typing: a 1-count nudge shows it
        t->mouse(t->opaque, 1, 0, c->buttons);
        v->phase = 7;
        c->due = now + 60 * MS;
        return false;
    case 7:
        if (!hw) { v->phase = 0; v->n = 20; c->due = now; return false; }   // still none: via the corner
        v->last_x = x; v->last_y = y;
        v->phase = 2;
        c->due = now;
        return false;
    case 4: case 5:                                 // open loop: 1-count packets
        if (v->n > 0) {
            t->mouse(t->opaque, v->phase == 4, v->phase == 5, c->buttons);
            v->n--;
            c->due = now + 4 * MS;
            return false;
        }
        if (v->phase == 4) { v->phase = 5; v->n = (int)(v->ty / 1.92 + 0.5); c->due = now; return false; }
        snprintf(c->done_reply, sizeof c->done_reply, "ok %d %d approx", v->tx, v->ty);
        return true;
    }
    // Closed loop, both axes at once (a straight-ish path from where the pointer is).
    if (v->waiting) {
        if (hw && (x != v->last_x || y != v->last_y)) { v->last_x = x; v->last_y = y; v->changed_at = now; }
        bool moved = v->changed_at > v->sent_at;
        // Settled: moved and quiet for 20 ms, or nothing happened in 150 ms (a packet too small to move it).
        if ((moved && now - v->changed_at < 20 * MS) || (!moved && now - v->sent_at < 150 * MS) ||
            now - v->sent_at < PACKET_GAP) {
            c->due = now + 4 * MS;
            return false;
        }
        v->waiting = false;
        v->stuck = moved ? 0 : v->stuck + 1;
    }
    if (!hw) { x = v->last_x; y = v->last_y; }
    int px = x + c->hot_x, py = y + c->hot_y;
    int err[2] = { v->tx - px, v->ty - py }, d[2] = { 0, 0 }, pos[2] = { px, py };
    bool more = false;
    for (int i = 0; i < 2; i++) {
        if (hw && v->ax[i].sent) {
            int moved = (pos[i] - v->ax[i].from) * (v->ax[i].sent > 0 ? 1 : -1);
            double g = (double)moved / abs(v->ax[i].sent);
            int b = bucket(v->ax[i].sent);
            if (moved > 0 && g > c->gain[b]) c->gain[b] = g;
        }
        int sign = err[i] > 0 ? 1 : err[i] < 0 ? -1 : 0;
        if (sign && v->ax[i].last_sign && sign != v->ax[i].last_sign) v->ax[i].flips++;
        if (sign) v->ax[i].last_sign = sign;
        // An axis is done on target, or within a pixel once it keeps stepping over it (a 1-count
        // packet moves ~2 px). It is moved again if the other axis's packets pushed it off.
        v->ax[i].done = !err[i] || (abs(err[i]) <= 1 && v->ax[i].flips >= 3);
        if (!v->ax[i].done) { d[i] = sign * counts_for(c, abs(err[i])); more = true; }
        v->ax[i].sent = d[i];
        v->ax[i].from = pos[i];
    }
    if (c->trace) fprintf(stderr, "beemu: control: moveto %d,%d: at %d,%d, packet %d,%d\n", v->tx, v->ty, px, py, d[0], d[1]);
    if (!more || ++v->iters > 80 || v->stuck >= 4) {
        if (hw) snprintf(c->done_reply, sizeof c->done_reply, "ok %d %d", px, py);
        else snprintf(c->done_reply, sizeof c->done_reply, "ok %d %d approx", v->tx, v->ty);
        return true;
    }
    t->mouse(t->opaque, d[0], d[1], c->buttons);
    if (hw) { v->last_x = x; v->last_y = y; }
    v->waiting = true;
    v->sent_at = now;
    v->changed_at = 0;
    c->due = now + 4 * MS;
    return false;
}

static void finish(control_t *c)
{
    if (c->trace) fprintf(stderr, "beemu: control: > %s\n", c->done_reply);
    pthread_mutex_lock(&c->mu);
    snprintf(c->cur->reply, sizeof c->cur->reply, "%s", c->done_reply);
    c->cur->done = true;
    c->cur = NULL;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    c->n_steps = c->pos = 0;
    c->due = UINT64_MAX;
}

uint64_t control_poll(control_t *c, const control_target_t *t, uint64_t now)
{
    for (int guard = 0; guard < 10000; guard++) {
        if (!c->cur) {
            pthread_mutex_lock(&c->mu);
            request_t *r = c->head;
            if (r) { c->head = r->next; if (!c->head) c->tail = NULL; c->cur = r; }
            pthread_mutex_unlock(&c->mu);
            if (!r) return UINT64_MAX;
            c->n_steps = c->pos = 0;
            if (c->trace) fprintf(stderr, "beemu: control: < %s\n", r->line);
            if (parse(c, t, r->line)) { finish(c); continue; }
            c->due = now;
        }
        if (now < c->due) return c->due;
        if (c->pos >= c->n_steps) { finish(c); continue; }
        step_t *s = &c->steps[c->pos];
        if (s->kind == ST_MOVETO) {
            if (moveto_step(c, t, now)) { c->pos++; if (c->pos >= c->n_steps) finish(c); }
            continue;
        }
        if (s->kind == ST_KEY) t->key(t->opaque, s->hid, s->down);
        else t->mouse(t->opaque, s->dx, s->dy, s->buttons);
        c->due = now + s->wait_ms * MS;
        c->pos++;
    }
    return now;
}
