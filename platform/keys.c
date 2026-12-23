#include "keys.h"
#include <stdlib.h>
#include <string.h>
#include <strings.h>

int key_hid_for_char(char ch, bool *shift)
{
    static const char *row1 = "1234567890";
    static const char *sh1 = "!@#$%^&*()";
    *shift = false;
    if (ch >= 'a' && ch <= 'z') return 0x04 + (ch - 'a');
    if (ch >= 'A' && ch <= 'Z') { *shift = true; return 0x04 + (ch - 'A'); }
    for (int i = 0; i < 10; i++) {
        if (ch == row1[i]) return 0x1E + i;
        if (ch == sh1[i]) { *shift = true; return 0x1E + i; }
    }
    static const struct { char c, s; int hid; } P[] = {
        { ' ', 0, 0x2C }, { '\n', 0, 0x28 }, { '\t', 0, 0x2B }, { '-', '_', 0x2D }, { '=', '+', 0x2E },
        { '[', '{', 0x2F }, { ']', '}', 0x30 }, { '\\', '|', 0x31 }, { ';', ':', 0x33 }, { '\'', '"', 0x34 },
        { '`', '~', 0x35 }, { ',', '<', 0x36 }, { '.', '>', 0x37 }, { '/', '?', 0x38 },
    };
    for (unsigned i = 0; i < sizeof P / sizeof P[0]; i++) {
        if (ch == P[i].c) return P[i].hid;
        if (P[i].s && ch == P[i].s) { *shift = true; return P[i].hid; }
    }
    return -1;
}

int key_hid_by_name(const char *name)
{
    static const struct { const char *name; int hid; } N[] = {
        { "enter", 0x28 }, { "return", 0x28 }, { "esc", 0x29 }, { "escape", 0x29 }, { "backspace", 0x2A },
        { "tab", 0x2B }, { "space", 0x2C }, { "capslock", 0x39 }, { "printscreen", 0x46 },
        { "scrolllock", 0x47 }, { "pause", 0x48 }, { "insert", 0x49 }, { "home", 0x4A }, { "pageup", 0x4B },
        { "delete", 0x4C }, { "end", 0x4D }, { "pagedown", 0x4E }, { "right", 0x4F }, { "left", 0x50 },
        { "down", 0x51 }, { "up", 0x52 }, { "numlock", 0x53 }, { "kpslash", 0x54 }, { "kpstar", 0x55 },
        { "kpminus", 0x56 }, { "kpplus", 0x57 }, { "kpenter", 0x58 }, { "kpdot", 0x63 }, { "menu", 0x65 },
        { "ctrl", 0xE0 }, { "control", 0xE0 }, { "lctrl", 0xE0 }, { "shift", 0xE1 }, { "lshift", 0xE1 },
        { "alt", 0xE2 }, { "lalt", 0xE2 }, { "command", 0xE2 }, { "cmd", 0xE2 },
        { "option", 0xE3 }, { "opt", 0xE3 }, { "win", 0xE3 }, { "gui", 0xE3 }, { "lgui", 0xE3 },
        { "minus", 0x2D }, { "equal", 0x2E }, { "leftbracket", 0x2F }, { "rightbracket", 0x30 },
        { "backslash", 0x31 }, { "semicolon", 0x33 }, { "quote", 0x34 }, { "grave", 0x35 }, { "comma", 0x36 },
        { "period", 0x37 }, { "slash", 0x38 },
        { "rctrl", 0xE4 }, { "rshift", 0xE5 }, { "ralt", 0xE6 }, { "rgui", 0xE7 },
    };
    if (!name || !*name) return -1;
    if (!name[1]) {                                     // one character: a letter, digit or punctuation
        bool shift;
        char c = name[0];
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        int hid = key_hid_for_char(c, &shift);
        return shift || c == ' ' || c == '\n' || c == '\t' ? -1 : hid;
    }
    for (unsigned i = 0; i < sizeof N / sizeof N[0]; i++)
        if (!strcasecmp(name, N[i].name)) return N[i].hid;
    if ((name[0] == 'f' || name[0] == 'F') && name[1] >= '1' && name[1] <= '9') {
        char *end;
        long n = strtol(name + 1, &end, 10);
        if (!*end && n >= 1 && n <= 12) return 0x3A + (int)n - 1;
    }
    if (!strncasecmp(name, "kp", 2) && name[2] >= '0' && name[2] <= '9' && !name[3])
        return name[2] == '0' ? 0x62 : 0x59 + (name[2] - '1');
    if (name[0] == '0' && (name[1] == 'x' || name[1] == 'X') && name[2]) {
        char *end;
        long v = strtol(name + 2, &end, 16);
        if (!*end && v > 0 && v <= 0xFF) return (int)v;
    }
    return -1;
}
