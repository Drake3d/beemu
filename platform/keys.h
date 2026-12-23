// Key names and characters as USB HID usages (what machine_key takes). Plain C, no SDL:
// shared by --script (main.c) and the control port (control.c).
#ifndef KEYS_H
#define KEYS_H

#include <stdbool.h>

// HID usage that types `ch` on a US keyboard (*shift: hold Shift with it), or -1. '\n' is Enter,
// '\t' Tab.
int key_hid_for_char(char ch, bool *shift);

// HID usage for a key name, or -1. Case is ignored. Names: a-z, 0-9, f1-f12, enter/return, esc/escape,
// tab, space, backspace, delete, insert, home, end, pageup, pagedown, up, down, left, right, capslock,
// shift/lshift/rshift, ctrl/control/lctrl/rctrl, alt/lalt/ralt, command/cmd (= left Alt, the BeOS
// Command key), option/opt/win/gui (= left GUI, the BeOS Option key), rgui, menu, printscreen,
// scrolllock, pause, numlock, kp0-kp9, kpenter, kpplus, kpminus, kpstar, kpslash, kpdot, a single
// punctuation character (- = [ ] \ ; ' ` , . /) or its name (minus, equal, leftbracket, rightbracket,
// backslash, semicolon, quote, grave, comma, period, slash), or a hex usage such as 0x28.
int key_hid_by_name(const char *name);

#endif
