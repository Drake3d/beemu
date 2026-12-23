// Live remote control (--control PORT): a TCP listener on 127.0.0.1 that lets another program drive a
// running VM with one-line text commands, while the window stays open. Plain C (POSIX sockets,
// pthreads), no SDL; the protocol is in control.c's header comment and README.md.
//
// Threads: a listener thread accepts clients and each client gets a thread that reads lines, queues
// them and waits for their reply. Nothing touches the machine there. The emulation thread calls
// control_poll() between machine_run() slices; that is where commands run, through the target's
// callbacks (machine_key / machine_mouse / machine_frame in beemu, fakes in tests/test_control.c).
// Commands run one at a time in arrival order; input commands are spread over host time (a key tap
// holds the key ~50 ms) without blocking the emulation loop, and their reply goes out when the last
// event has been delivered.
#ifndef CONTROL_H
#define CONTROL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct control control_t;

typedef struct {
    void *opaque;
    void (*key)(void *opaque, int hid_usage, bool down);
    void (*mouse)(void *opaque, int dx, int dy, uint8_t buttons);   // buttons: 1 left, 2 right, 4 middle
    // The current guest frame (XRGB8888, pitch = w * 4), or NULL.
    const uint32_t *(*frame)(void *opaque, int *w, int *h);
    // Top-left of the guest's hardware cursor image in screen pixels; false if there is none (VESA).
    bool (*cursor)(void *opaque, int *x, int *y);
    const char *(*card)(void *opaque);                              // "vga" or "g400"
} control_target_t;

// Listen on 127.0.0.1:port (0 = any free port; control_port() says which). NULL with a message in
// err on failure.
control_t *control_create(int port, char *err, size_t errlen);
int        control_port(const control_t *c);
// Run what is due at host time now_ns (ns, any monotonic clock). Returns the time at which it wants
// to be called next (UINT64_MAX if idle: new commands are picked up by the next call anyway).
uint64_t   control_poll(control_t *c, const control_target_t *t, uint64_t now_ns);
// A client sent "quit" (its reply has been queued): the frontend should exit as if the window closed.
bool       control_quit_requested(const control_t *c);
// Mouse buttons the control port holds down (button ... down), for merging with the window's own.
uint8_t    control_buttons(const control_t *c);
// Stops the threads, answers anything pending with "err shutting down", closes the sockets.
void       control_destroy(control_t *c);

#endif
