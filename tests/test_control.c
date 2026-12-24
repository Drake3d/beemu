// Control port (platform/control.c): the line protocol over a real loopback socket, against a fake
// machine with a fake clock. Checks the events each command delivers (keys, chords, typing, mouse
// packets, buttons), their timing, screenshots, closed-loop moveto against a pointer with its own
// acceleration and hot spot, the open-loop fallback, errors, pipelining, quit and shutdown.
#include "control.h"
#include "keys.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int g_fail, g_run;
#define CHECK(cond, msg) do { g_run++; if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } } while (0)

#define MS 1000000ull
static uint64_t g_now = 1000 * MS;

/* ---- fake machine ---- */
typedef struct { char kind; int a, b, c; uint64_t t; } ev_t;   // 'k' hid down, 'm' dx dy buttons
static ev_t g_ev[4096];
static int  g_nev;
static bool g_hw_cursor = true;
static bool g_hidden;                           // BeOS hides the pointer while typing, until it moves
static double g_px = 400, g_py = 300;           // pointer (hot spot) position, screen pixels
static const int HOT_X = 5, HOT_Y = 3, SCR_W = 1024, SCR_H = 768;
static uint32_t g_fb[64 * 48];

static void f_key(void *o, int hid, bool down)
{
    (void)o;
    if (g_nev < 4096) g_ev[g_nev++] = (ev_t){ 'k', hid, down, 0, g_now };
}

// A pointer with acceleration unlike the control port's guess: 1.3 x (1 + 1.1 |d|) px per count.
static double accel(int d) { return 1.3 * (1 + 1.1 * abs(d)) * d; }
// Speed mode (like Dano's input_server): linear, but a packet of 3+ counts within 40 ms of the previous
// one moves 4x as far. Records how far the pointer ever went past g_track_x (moving left from the right).
static bool g_speed_mode;
static uint64_t g_last_packet;
static int g_track_x = -1, g_overshoot;

static void f_mouse(void *o, int dx, int dy, uint8_t buttons)
{
    (void)o;
    if (g_nev < 4096) g_ev[g_nev++] = (ev_t){ 'm', dx, dy, buttons, g_now };
    if (dx || dy) g_hidden = false;
    if (g_speed_mode) {
        bool fast = g_now - g_last_packet < 40 * MS;          // small packets stay ~1 px per count
        g_px += (fast && abs(dx) >= 3 ? 4.4 : 1.1) * dx; g_py += (fast && abs(dy) >= 3 ? 4.4 : 1.1) * dy;
        g_last_packet = g_now;
    } else {
        g_px += accel(dx); g_py += accel(dy);
    }
    if (g_track_x >= 0 && g_track_x - (int)g_px > g_overshoot) g_overshoot = g_track_x - (int)g_px;
    if (g_px < 0) g_px = 0;
    if (g_py < 0) g_py = 0;
    if (g_px > SCR_W - 1) g_px = SCR_W - 1;
    if (g_py > SCR_H - 1) g_py = SCR_H - 1;
}

static const uint32_t *f_frame(void *o, int *w, int *h) { (void)o; *w = 64; *h = 48; return g_fb; }

static bool f_cursor(void *o, int *x, int *y)
{
    (void)o;
    if (!g_hw_cursor || g_hidden) return false;
    *x = (int)g_px - HOT_X;
    *y = (int)g_py - HOT_Y;
    return true;
}

static const char *f_card(void *o) { (void)o; return g_hw_cursor ? "g400" : "vga"; }

static const control_target_t T = { NULL, f_key, f_mouse, f_frame, f_cursor, f_card };

/* ---- client ---- */
static int connect_to(int port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = { .sin_len = sizeof a, .sin_family = AF_INET, .sin_port = htons((uint16_t)port) };
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) < 0) { close(fd); return -1; }
    return fd;
}

static char g_in[65536];
static size_t g_have;

// Next reply line from fd, driving control_poll (1 ms of fake time per round) meanwhile.
static bool reply(control_t *c, int fd, char *out, size_t len)
{
    for (int round = 0; round < 60000; round++) {
        char *nl = memchr(g_in, '\n', g_have);
        if (nl) {
            size_t n = (size_t)(nl - g_in);
            snprintf(out, len, "%.*s", (int)n, g_in);
            memmove(g_in, nl + 1, g_have - n - 1);
            g_have -= n + 1;
            return true;
        }
        if (c) control_poll(c, &T, g_now);
        struct pollfd p = { fd, POLLIN, 0 };
        if (poll(&p, 1, 0) > 0) {
            ssize_t k = recv(fd, g_in + g_have, sizeof g_in - g_have, 0);
            if (k <= 0) return false;
            g_have += (size_t)k;
            continue;
        }
        g_now += MS;
        usleep(50);
    }
    return false;
}

static void say(int fd, const char *text) { send(fd, text, strlen(text), 0); }

static bool cmd(control_t *c, int fd, const char *line, char *out, size_t len)
{
    char buf[8192];
    snprintf(buf, sizeof buf, "%s\n", line);
    g_nev = 0;
    say(fd, buf);
    return reply(c, fd, out, len);
}

static bool starts(const char *s, const char *p) { return !strncmp(s, p, strlen(p)); }

int main(void)
{
    // Key names.
    bool sh;
    CHECK(key_hid_by_name("a") == 0x04 && key_hid_by_name("Z") == 0x1D && key_hid_by_name("1") == 0x1E, "letters, digits");
    CHECK(key_hid_by_name("Enter") == 0x28 && key_hid_by_name("esc") == 0x29 && key_hid_by_name("f1") == 0x3A &&
          key_hid_by_name("F12") == 0x45 && key_hid_by_name("f13") == -1, "named keys, F keys");
    CHECK(key_hid_by_name("command") == 0xE2 && key_hid_by_name("alt") == 0xE2 && key_hid_by_name("option") == 0xE3 &&
          key_hid_by_name("ctrl") == 0xE0 && key_hid_by_name("rshift") == 0xE5, "modifiers (Command = Alt, Option = GUI)");
    CHECK(key_hid_by_name("/") == 0x38 && key_hid_by_name("?") == -1 && key_hid_by_name("0x4c") == 0x4C &&
          key_hid_by_name("kp0") == 0x62 && key_hid_by_name("backslash") == 0x31 && key_hid_by_name("kp1") == 0x59 && key_hid_by_name("bogus") == -1, "punctuation, hex, keypad");
    CHECK(key_hid_for_char('?', &sh) == 0x38 && sh && key_hid_for_char('\t', &sh) == 0x2B && !sh, "characters");

    char err[256], r[1024];
    control_t *c = control_create(0, err, sizeof err);
    CHECK(c != NULL, err);
    if (!c) return 1;
    int port = control_port(c);
    CHECK(port > 0, "ephemeral port");
    int fd = connect_to(port);
    CHECK(fd >= 0, "connect to 127.0.0.1");

    CHECK(cmd(c, fd, "help", r, sizeof r) && starts(r, "ok commands:"), "help");
    g_px = 100; g_py = 50;
    CHECK(cmd(c, fd, "status", r, sizeof r) && !strcmp(r, "ok running card=g400 width=64 height=48 pointer=95,47"),
          "status (hot spot not learned yet: the image's corner)");

    // key tap: down, 50 ms, up, 50 ms before the reply.
    uint64_t t0 = g_now;
    CHECK(cmd(c, fd, "key a", r, sizeof r) && !strcmp(r, "ok"), "key a");
    CHECK(g_nev == 2 && g_ev[0].kind == 'k' && g_ev[0].a == 0x04 && g_ev[0].b && !g_ev[1].b &&
          g_ev[1].t - g_ev[0].t >= 50 * MS && g_now - t0 >= 100 * MS, "key tap timing");
    CHECK(cmd(c, fd, "key alt+w", r, sizeof r) && !strcmp(r, "ok") && g_nev == 4 && g_ev[0].a == 0xE2 && g_ev[0].b &&
          g_ev[1].a == 0x1A && g_ev[1].b && g_ev[2].a == 0x1A && !g_ev[2].b && g_ev[3].a == 0xE2 && !g_ev[3].b, "chord alt+w");
    CHECK(cmd(c, fd, "key ctrl+shift down", r, sizeof r) && g_nev == 2 && g_ev[0].a == 0xE0 && g_ev[1].a == 0xE1 &&
          g_ev[1].b, "chord down");
    CHECK(cmd(c, fd, "key ctrl+shift up", r, sizeof r) && g_nev == 2 && g_ev[0].a == 0xE1 && !g_ev[0].b && g_ev[1].a == 0xE0,
          "chord up, reverse order");
    CHECK(cmd(c, fd, "key nosuchkey", r, sizeof r) && starts(r, "err unknown key") && g_nev == 0, "unknown key");
    CHECK(cmd(c, fd, "key a sideways", r, sizeof r) && starts(r, "err") && g_nev == 0, "bad key mode");

    // type: Shift around capitals, escapes.
    CHECK(cmd(c, fd, "type Hi\\n", r, sizeof r) && !strcmp(r, "ok 3"), "type reply counts characters");
    static const int want[][2] = { { 0xE1, 1 }, { 0x0B, 1 }, { 0x0B, 0 }, { 0xE1, 0 }, { 0x0C, 1 }, { 0x0C, 0 }, { 0x28, 1 }, { 0x28, 0 } };
    bool ok = g_nev == 8;
    for (int i = 0; ok && i < 8; i++) ok = g_ev[i].kind == 'k' && g_ev[i].a == want[i][0] && g_ev[i].b == want[i][1];
    CHECK(ok, "type events");
    CHECK(cmd(c, fd, "type caf\xC3\xA9", r, sizeof r) && starts(r, "err cannot type") && g_nev == 0, "non-ASCII refused, nothing typed");

    // mouse: split into packets of at most 100 counts.
    CHECK(cmd(c, fd, "mouse 250 -30", r, sizeof r) && !strcmp(r, "ok"), "mouse");
    CHECK(g_nev == 3 && g_ev[0].a == 100 && g_ev[0].b == -30 && g_ev[1].a == 100 && g_ev[1].b == 0 && g_ev[2].a == 50 &&
          g_ev[2].c == 0, "mouse packets");
    CHECK(cmd(c, fd, "mouse 1", r, sizeof r) && starts(r, "err usage"), "mouse usage");
    CHECK(cmd(c, fd, "click right", r, sizeof r) && g_nev == 2 && g_ev[0].c == 2 && g_ev[1].c == 0 &&
          g_ev[1].t - g_ev[0].t >= 80 * MS, "click right");
    CHECK(cmd(c, fd, "click 2", r, sizeof r) && g_nev == 4 && g_ev[0].c == 1 && g_ev[1].c == 0 && g_ev[2].c == 1, "double click");
    CHECK(cmd(c, fd, "button left down", r, sizeof r) && g_nev == 1 && g_ev[0].c == 1 && control_buttons(c) == 1, "button down");
    CHECK(cmd(c, fd, "mouse 5 5", r, sizeof r) && g_nev == 1 && g_ev[0].c == 1, "drag keeps the button");
    CHECK(cmd(c, fd, "button left up", r, sizeof r) && g_nev == 1 && g_ev[0].c == 0 && control_buttons(c) == 0, "button up");
    CHECK(cmd(c, fd, "button up left", r, sizeof r) && starts(r, "err"), "button usage");

    // screenshot
    char path[256];
    snprintf(path, sizeof path, "/tmp/beemu_test_control_%d.png", (int)getpid());
    for (int i = 0; i < 64 * 48; i++) g_fb[i] = (uint32_t)i * 2654435761u;
    char line[512];
    snprintf(line, sizeof line, "screenshot %s", path);
    CHECK(cmd(c, fd, line, r, sizeof r) && strstr(r, "64x48") && starts(r, "ok"), "screenshot reply");
    FILE *f = fopen(path, "rb");
    unsigned char sig[8] = { 0 };
    CHECK(f && fread(sig, 1, 8, f) == 8 && !memcmp(sig, "\x89PNG\r\n\x1a\n", 8), "screenshot is a PNG");
    if (f) fclose(f);
    unlink(path);
    CHECK(cmd(c, fd, "screenshot /nonexistent/dir/x.png", r, sizeof r) && starts(r, "err cannot write"), "screenshot error");

    // moveto, closed loop: lands on the pixel (or next to it) despite a different acceleration.
    static const int targets[][2] = { { 512, 384 }, { 0, 0 }, { 1, 767 }, { 1023, 3 }, { 37, 211 } };
    for (unsigned i = 0; i < sizeof targets / sizeof targets[0]; i++) {
        snprintf(line, sizeof line, "moveto %d %d", targets[i][0], targets[i][1]);
        int x = -1, y = -1;
        bool got = cmd(c, fd, line, r, sizeof r) && sscanf(r, "ok %d %d", &x, &y) == 2 && !strstr(r, "approx");
        CHECK(got && x == (int)g_px && y == (int)g_py, "moveto reports where the pointer is");
        CHECK(abs(x - targets[i][0]) <= 1 && abs(y - targets[i][1]) <= 1, line);
        int slams = 0;
        for (int k = 0; k < g_nev; k++) slams += g_ev[k].a == -100 && g_ev[k].b == -100;
        CHECK(i == 0 ? slams > 0 : slams == 0, "only the first moveto goes via the corner");
    }
    snprintf(line, sizeof line, "ok %d %d", (int)g_px, (int)g_py);
    CHECK(cmd(c, fd, "pointer", r, sizeof r) && !strcmp(r, line), "pointer, hot spot learned");
    CHECK(cmd(c, fd, "moveto 5", r, sizeof r) && starts(r, "err usage"), "moveto usage");
    uint64_t t1 = g_now;
    int ex = 0, ey = 0;
    CHECK(cmd(c, fd, "moveto 3000 100", r, sizeof r) && sscanf(r, "ok %d %d", &ex, &ey) == 2 && ex == 1023 && abs(ey - 100) <= 1,
          "moveto off screen stops at the edge");
    CHECK(g_now - t1 < 3000 * MS, "... without trying for long");

    // Without a hardware cursor: the open-loop fallback.
    // Speed-dependent acceleration: the first packets are slow, later ones fast. Sizing packets by
    // the slowest gain seen would overshoot; the port must stay on the near side of the target.
    // A fresh instance, so no gain has been learned yet.
    g_speed_mode = true;
    control_t *c3 = control_create(0, err, sizeof err);
    int fd3 = c3 ? connect_to(control_port(c3)) : -1;
    CHECK(fd3 >= 0 && cmd(c3, fd3, "moveto 1000 200", r, sizeof r) && starts(r, "ok"), "moveto, speed mode: start");
    static const int legs[] = { 700, 420, 300, 60 };
    for (unsigned i = 0; fd3 >= 0 && i < sizeof legs / sizeof legs[0]; i++) {
        g_now += 500 * MS;                  // a pause, as between a client's commands: the first packet is slow
        g_track_x = legs[i]; g_overshoot = 0;
        int sx = 0, sy = 0;
        snprintf(line, sizeof line, "moveto %d 200", legs[i]);
        CHECK(cmd(c3, fd3, line, r, sizeof r) && sscanf(r, "ok %d %d", &sx, &sy) == 2 && abs(sx - legs[i]) <= 1,
              "moveto, speed mode: lands");
        CHECK(g_overshoot <= 2, "moveto, speed mode: never far past the target");
        if (g_overshoot > 2) printf("  %s: overshoot %d px\n", line, g_overshoot);
    }
    g_track_x = -1; g_speed_mode = false;
    g_have = 0;
    if (fd3 >= 0) close(fd3);
    control_destroy(c3);

    // Pointer hidden (typing): nudged back into view, not sent through the corner.
    g_hidden = true;
    int hx = 0, hy = 0;
    CHECK(cmd(c, fd, "moveto 333 222", r, sizeof r) && sscanf(r, "ok %d %d", &hx, &hy) == 2 && abs(hx - 333) <= 1 &&
          abs(hy - 222) <= 1, "moveto with the pointer hidden");
    int slams = 0;
    for (int k = 0; k < g_nev; k++) slams += g_ev[k].a == -100 && g_ev[k].b == -100;
    CHECK(slams == 0 && g_nev > 0 && g_ev[0].a == 1 && g_ev[0].b == 0, "hidden pointer: a nudge, no corner trip");

    g_hw_cursor = false;
    CHECK(cmd(c, fd, "moveto 100 40", r, sizeof r) && !strcmp(r, "ok 100 40 approx"), "moveto approx");
    int ones = 0;
    for (int i = 0; i < g_nev; i++) ones += g_ev[i].a == 1 || g_ev[i].b == 1;
    CHECK(ones == 1 + (int)(100 / 1.92 + 0.5) + (int)(40 / 1.92 + 0.5), "open loop: a nudge, then 1-count packets");
    CHECK(cmd(c, fd, "pointer", r, sizeof r) && starts(r, "err no hardware cursor"), "pointer without a cursor");
    CHECK(cmd(c, fd, "status", r, sizeof r) && !strcmp(r, "ok running card=vga width=64 height=48"), "status, vga");
    g_hw_cursor = true;

    // Protocol details: unknown commands, CRLF, empty lines, pipelining, overlong lines.
    CHECK(cmd(c, fd, "frobnicate", r, sizeof r) && starts(r, "err unknown command"), "unknown command");
    say(fd, "\n   \r\nkey a\r\nkey b\n");
    g_nev = 0;
    CHECK(reply(c, fd, r, sizeof r) && !strcmp(r, "ok") && reply(c, fd, r, sizeof r) && !strcmp(r, "ok") && g_nev == 4 &&
          g_ev[0].a == 0x04 && g_ev[2].a == 0x05, "pipelined commands, CRLF, empty lines skipped");
    static char big[10000];
    memset(big, 'x', sizeof big - 2);
    big[sizeof big - 2] = '\n';
    say(fd, big);
    CHECK(reply(c, fd, r, sizeof r) && !strcmp(r, "err line too long"), "overlong line");
    CHECK(cmd(c, fd, "key c", r, sizeof r) && !strcmp(r, "ok"), "next command after an overlong line");

    // A second client is served too, in order.
    int fd2 = connect_to(port);
    CHECK(fd2 >= 0 && cmd(c, fd2, "pointer", r, sizeof r) && starts(r, "ok"), "second client");

    CHECK(cmd(c, fd, "quit", r, sizeof r) && !strcmp(r, "ok bye") && control_quit_requested(c), "quit");

    // Shutdown answers what is still waiting.
    say(fd2, "status\n");
    usleep(300000);                      // let the client thread queue it
    control_destroy(c);
    g_have = 0;
    CHECK(reply(NULL, fd2, r, sizeof r) && !strcmp(r, "err shutting down"), "pending command at shutdown");
    close(fd);
    close(fd2);
    CHECK(connect_to(port) < 0, "listener closed");

    printf("control: %d checks, %d failed\n", g_run, g_fail);
    return g_fail != 0;
}
