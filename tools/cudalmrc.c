/* cudalmrc: client for `cudalm remote` - the cudalm TUI of another machine in this terminal.
 *   cudalmrc [-p port] [-k keyfile] [-s session] host       attach (starts the session if new); Ctrl+] detaches
 *   cudalmrc -l host                                          list sessions        cudalmrc --kill -s name host   end one
 *   cudalmrc -e "keys" [-t secs] [--plain] host               scripted: send keys (\r \n \e \t \xHH, \p = 1 s pause),
 *                                                             print what comes back for secs (default 3), detach
 * Key: ~/.cudalm/remote.key (Windows %USERPROFILE%\.cudalm\remote.key), a copy of the server's remote.key.
 * Build: gcc -O2 -o cudalmrc cudalmrc.c [-lws2_32 on Windows]   (wire format and HMAC: ../remote.h) */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET SK;
#define closesk closesocket
#else
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <netdb.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#include <time.h>
typedef int SK;
#define closesk close
#endif
#include <stdio.h>
#include <stdlib.h>
#include "../remote.h"

static SK g_s; static char g_end[400];
static int sendall(const void *p, size_t n) { for (size_t q = 0; q < n;) { int k = send(g_s, (const char *)p + q, (int)(n - q), 0); if (k <= 0) return 0; q += (size_t)k; } return 1; }
static int sendf(int t, const void *p, uint32_t n) { unsigned char h[5]; rm_hdr(h, t, n); return sendall(h, 5) && (!n || sendall(p, n)); }
static int recvall(void *b, size_t n) { for (size_t q = 0; q < n;) { int k = recv(g_s, (char *)b + q, (int)(n - q), 0); if (k <= 0) return 0; q += (size_t)k; } return 1; }
static int frame(int *t, unsigned char **p, uint32_t *n) {
    unsigned char h[5]; *p = NULL;
    if (!recvall(h, 5)) return 0;
    *t = h[0]; *n = rm_u32(h + 1); if (*n > RM_MAXF) return 0;
    *p = (unsigned char *)malloc(*n + 1); if (!*p || !recvall(*p, *n)) return 0;
    (*p)[*n] = 0; return 1;
}
static void out(const void *p, size_t n) { fwrite(p, 1, n, stdout); fflush(stdout); }
static void plain(const unsigned char *p, size_t n) {   /* drop VT sequences, cursor moves -> newlines (for logs/tests) */
    static int st = 0;
    for (size_t i = 0; i < n; i++) { unsigned char c = p[i];
        if (st == 0) { if (c == 27) st = 1; else if (c >= 32 || c == '\n' || c == '\t' || c >= 128) putchar(c); }
        else if (st == 1) st = c == '[' ? 2 : c == ']' ? 3 : 0;
        else if (st == 2) { if (c >= 0x40 && c <= 0x7e) { if (c == 'H' || c == 'f') putchar('\n'); st = 0; } }
        else if (st == 3) { if (c == 7) st = 0; else if (c == 27) st = 1; } }
    fflush(stdout);
}
static size_t unesc(const char *s, char *o) {
    size_t n = 0;
    for (; *s; s++) {
        if (*s != '\\' || !s[1]) { o[n++] = *s; continue; }
        s++;
        switch (*s) { case 'r': o[n++] = '\r'; break; case 'n': o[n++] = '\n'; break; case 't': o[n++] = '\t'; break; case 'e': o[n++] = 27; break;
            case 'p': o[n++] = 0; break;                                   /* pause marker */
            case 'x': { unsigned v = 0; int k; for (k = 0; k < 2 && s[1] && strchr("0123456789abcdefABCDEF", s[1]); k++) { char c = *++s; v = v * 16 + (c <= '9' ? c - '0' : (c | 32) - 'a' + 10); } o[n++] = (char)v; break; }
            default: o[n++] = *s; }
    }
    return n;
}
static double now_s(void) {
#ifdef _WIN32
    return GetTickCount64() / 1000.0;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9;
#endif
}
static int readable(int ms) {
    fd_set f; struct timeval tv = {ms / 1000, (ms % 1000) * 1000}; FD_ZERO(&f); FD_SET(g_s, &f);
    return select((int)g_s + 1, &f, NULL, NULL, &tv) > 0;
}
static int handle(int t, unsigned char *p, uint32_t n, int pl) {   /* 0 = connection is over */
    if (t == RM_OUT) { if (pl) plain(p, n); else out(p, n); return 1; }
    if (t == RM_LIST || t == RM_MSG) { out(p, n); if (n && p[n - 1] != '\n') out("\n", 1); return 1; }
    if (t == RM_EXIT) { snprintf(g_end, sizeof g_end, "%.*s", (int)n, (char *)p); return 0; }
    return 1;
}
static void term_size(int *c, int *r) {
    *c = 120; *r = 40;
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO b;
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &b)) { *c = b.srWindow.Right - b.srWindow.Left + 1; *r = b.srWindow.Bottom - b.srWindow.Top + 1; }
#else
    struct winsize w; if (!ioctl(1, TIOCGWINSZ, &w) && w.ws_col) { *c = w.ws_col; *r = w.ws_row; }
#endif
}
static int send_size(int c, int r) { unsigned char b[4] = {(unsigned char)c, (unsigned char)(c >> 8), (unsigned char)r, (unsigned char)(r >> 8)}; return sendf(RM_SIZE, b, 4); }

#ifdef _WIN32
static HANDLE g_done;
static DWORD WINAPI rx(void *u) { int t; unsigned char *p; uint32_t n; (void)u;
    while (frame(&t, &p, &n)) { int go = handle(t, p, n, 0); free(p); if (!go) break; }
    if (!g_end[0]) snprintf(g_end, sizeof g_end, "connection closed");
    SetEvent(g_done); return 0; }
static void interactive(const char *host, const char *sess) {
    HANDLE hi = GetStdHandle(STD_INPUT_HANDLE), ho = GetStdHandle(STD_OUTPUT_HANDLE); DWORD mi, mo; UINT cp = GetConsoleOutputCP();
    int cols, rows, detach = 0; WCHAR hs = 0; char ttl[300];
    GetConsoleMode(hi, &mi); GetConsoleMode(ho, &mo);
    SetConsoleMode(hi, ENABLE_VIRTUAL_TERMINAL_INPUT | ENABLE_WINDOW_INPUT);
    SetConsoleMode(ho, mo | ENABLE_VIRTUAL_TERMINAL_PROCESSING | DISABLE_NEWLINE_AUTO_RETURN); SetConsoleOutputCP(65001);
    snprintf(ttl, sizeof ttl, "cudalm remote: %s/%s  (Ctrl+] detaches)", host, sess); SetConsoleTitleA(ttl);
    out("\x1b[?1049h\x1b[H\x1b[2J", 14);
    term_size(&cols, &rows);
    g_done = CreateEventA(NULL, TRUE, FALSE, NULL); CloseHandle(CreateThread(NULL, 0, rx, NULL, 0, NULL));
    HANDLE ev[2] = {hi, g_done};
    for (;;) {
        DWORD w = WaitForMultipleObjects(2, ev, FALSE, 15000);
        if (w == WAIT_OBJECT_0 + 1) break;
        if (w == WAIT_TIMEOUT) { if (!sendf(RM_PING, NULL, 0)) break; continue; }
        INPUT_RECORD rec[128]; DWORD k; char b[2048]; int bn = 0;
        if (!ReadConsoleInputW(hi, rec, 128, &k)) break;
        for (DWORD i = 0; i < k && !detach; i++) {
            if (rec[i].EventType == WINDOW_BUFFER_SIZE_EVENT) { int c, r; term_size(&c, &r); if (c != cols || r != rows) { cols = c; rows = r; send_size(c, r); } continue; }
            if (rec[i].EventType != KEY_EVENT || !rec[i].Event.KeyEvent.bKeyDown) continue;
            WCHAR c = rec[i].Event.KeyEvent.uChar.UnicodeChar; if (!c) continue;
            if (c == 0x1d) { detach = 1; break; }
            for (int rep = rec[i].Event.KeyEvent.wRepeatCount ? rec[i].Event.KeyEvent.wRepeatCount : 1; rep > 0 && bn < 2040; rep--) {
                unsigned u = c;
                if (c >= 0xD800 && c < 0xDC00) { hs = c; break; }
                if (c >= 0xDC00 && c < 0xE000) { if (!hs) break; u = 0x10000 + ((hs - 0xD800) << 10) + (c - 0xDC00); hs = 0; }
                if (u < 0x80) b[bn++] = (char)u;
                else if (u < 0x800) { b[bn++] = (char)(0xC0 | u >> 6); b[bn++] = (char)(0x80 | (u & 63)); }
                else if (u < 0x10000) { b[bn++] = (char)(0xE0 | u >> 12); b[bn++] = (char)(0x80 | (u >> 6 & 63)); b[bn++] = (char)(0x80 | (u & 63)); }
                else { b[bn++] = (char)(0xF0 | u >> 18); b[bn++] = (char)(0x80 | (u >> 12 & 63)); b[bn++] = (char)(0x80 | (u >> 6 & 63)); b[bn++] = (char)(0x80 | (u & 63)); }
            }
        }
        if (bn && !sendf(RM_IN, b, (uint32_t)bn)) break;
        if (detach) { snprintf(g_end, sizeof g_end, "detached from '%s' (it keeps running; reattach with -s %s)", sess, sess); break; }
    }
    out("\x1b[0m\x1b[?1049l", 12);
    SetConsoleMode(hi, mi); SetConsoleMode(ho, mo); SetConsoleOutputCP(cp);
}
#else
static void interactive(const char *host, const char *sess) {
    struct termios o, r; int cols, rows; double ping = now_s();
    tcgetattr(0, &o); r = o; cfmakeraw(&r); tcsetattr(0, TCSANOW, &r);
    printf("\x1b]0;cudalm remote: %s/%s  (Ctrl+] detaches)\x07\x1b[?1049h\x1b[H\x1b[2J", host, sess); fflush(stdout);
    term_size(&cols, &rows);
    for (;;) {
        struct pollfd q[2] = {{0, POLLIN, 0}, {g_s, POLLIN, 0}};
        int k = poll(q, 2, 500);
        int c, rr; term_size(&c, &rr); if (c != cols || rr != rows) { cols = c; rows = rr; if (!send_size(c, rr)) break; }
        if (now_s() - ping > 15) { ping = now_s(); if (!sendf(RM_PING, NULL, 0)) break; }
        if (k <= 0) continue;
        if (q[1].revents) { int t; unsigned char *p; uint32_t n; if (!frame(&t, &p, &n)) { if (!g_end[0]) snprintf(g_end, sizeof g_end, "connection closed"); break; }
            int go = handle(t, p, n, 0); free(p); if (!go) break; }
        if (q[0].revents) { char b[1024]; ssize_t n = read(0, b, sizeof b); if (n <= 0) break;
            char *d = (char *)memchr(b, 0x1d, (size_t)n);
            if (d) { if (d > b) sendf(RM_IN, b, (uint32_t)(d - b)); snprintf(g_end, sizeof g_end, "detached from '%s' (it keeps running; reattach with -s %s)", sess, sess); break; }
            if (!sendf(RM_IN, b, (uint32_t)n)) break; }
    }
    printf("\x1b[0m\x1b[?1049l"); fflush(stdout); tcsetattr(0, TCSANOW, &o);
}
#endif

int main(int argc, char **argv) {
    const char *host = NULL, *port = "8092", *kf = NULL, *sess = "main", *keys = NULL; int fl = 0, pl = 0; double secs = 3; char kd[1024], key[256];
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "-p") && v) { port = v; i++; } else if (!strcmp(a, "-k") && v) { kf = v; i++; } else if (!strcmp(a, "-s") && v) { sess = v; i++; }
        else if (!strcmp(a, "-e") && v) { keys = v; i++; } else if (!strcmp(a, "-t") && v) { secs = atof(v); i++; }
        else if (!strcmp(a, "-l")) fl |= RMF_LIST; else if (!strcmp(a, "--kill")) fl |= RMF_KILL; else if (!strcmp(a, "--plain")) pl = 1;
        else if (a[0] != '-' && !host) host = a;
        else { host = NULL; break; }
    }
    if (!host) { fprintf(stderr,
        "usage: cudalmrc [-p 8092] [-k keyfile] [-s session] <host>   the cudalm TUI on <host> (cudalm remote); Ctrl+] detaches\n"
        "       cudalmrc -l <host>                list sessions\n"
        "       cudalmrc --kill -s <name> <host>  end a session (like closing its console window)\n"
        "       cudalmrc -e \"keys\" [-t secs] [--plain] -s <name> <host>   send keys (\\r \\e \\xHH, \\p pause), print output\n"
        "key: ~/.cudalm/remote.key = a copy of the server's remote.key (cudalm remote --new-key makes one)\n"); return 1; }
    if (!kf) { const char *h = getenv("USERPROFILE"); if (!h) h = getenv("HOME"); snprintf(kd, sizeof kd, "%s/.cudalm/remote.key", h ? h : "."); kf = kd; }
    size_t kn = rm_key_load(kf, key, sizeof key);
    if (!kn) { fprintf(stderr, "cudalmrc: no key in %s - copy remote.key from the cudalm folder on the server there\n", kf); return 1; }
    if (!rm_name_ok(sess, strlen(sess))) { fprintf(stderr, "cudalmrc: session names are 1-32 of a-z A-Z 0-9 . _ -\n"); return 1; }
#ifdef _WIN32
    WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd);
#endif
    struct addrinfo hints, *ai = NULL; memset(&hints, 0, sizeof hints); hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port, &hints, &ai) || !ai) { fprintf(stderr, "cudalmrc: cannot resolve %s\n", host); return 1; }
    g_s = socket(ai->ai_family, SOCK_STREAM, IPPROTO_TCP);
    if (connect(g_s, ai->ai_addr, (int)ai->ai_addrlen)) { fprintf(stderr, "cudalmrc: cannot connect to %s:%s (is `cudalm remote` running there, port open?)\n", host, port); return 1; }
    freeaddrinfo(ai);
    int t; unsigned char *p; uint32_t n;
    if (!frame(&t, &p, &n) || t != RM_CHAL || n != 47 || memcmp(p, RM_MAGIC, 15)) { fprintf(stderr, "cudalmrc: %s:%s is not a cudalm remote server\n", host, port); return 1; }
    int cols, rows; size_t sl = strlen(sess); unsigned char h[32 + 5 + 32], m[32 + 5 + 32];
    if (keys) { cols = 120; rows = 40; } else term_size(&cols, &rows);
    h[32] = (unsigned char)cols; h[33] = (unsigned char)(cols >> 8); h[34] = (unsigned char)rows; h[35] = (unsigned char)(rows >> 8); h[36] = (unsigned char)fl;
    memcpy(h + 37, sess, sl); memcpy(m, p + 15, 32); memcpy(m + 32, h + 32, 5 + sl); free(p);
    rm_hmac(key, kn, m, 37 + sl, h);
    if (!sendf(RM_HELLO, h, (uint32_t)(37 + sl))) { fprintf(stderr, "cudalmrc: connection lost\n"); return 1; }
    if (fl) { while (frame(&t, &p, &n)) { int go = handle(t, p, n, 0); free(p); if (!go) break; } }
    else if (keys) {
        char *kb = (char *)malloc(strlen(keys) + 1); size_t kn2 = unesc(keys, kb), a = 0; double t0 = now_s(), until = t0 + 1.0; int sent = 0, alive = 1;
        while (alive) {
            double left = until - now_s();
            if (left <= 0) {
                if (sent) break;
                size_t b = a; while (b < kn2 && kb[b]) b++;
                if (b > a && !sendf(RM_IN, kb + a, (uint32_t)(b - a))) break;
                if (b < kn2) { a = b + 1; until = now_s() + 1.0; } else { sent = 1; until = now_s() + secs; }
                continue;
            }
            if (readable((int)(left * 1000) + 1)) { if (!frame(&t, &p, &n)) break; alive = handle(t, p, n, pl); free(p); }
        }
        free(kb); printf("\n");
    }
    else interactive(host, sess);
    closesk(g_s);
    if (g_end[0]) fprintf(stderr, "%s\n", g_end);
    return 0;
}
