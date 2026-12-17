/* remote.cuh: `cudalm remote` - the cudalm TUI over the network (client: tools/cudalmrc.c, wire format: remote.h).
 * Each named session is a cudalm TUI running in a Windows pseudo console (ConPTY, Windows 10 1809+). Sessions outlive their
 * clients: detach, reconnect later (any machine with the key) and the screen is repainted; a training started from the TUI
 * keeps running in between. A new client on an attached session takes it over. Stopping the server closes every session's
 * console, as closing a console window would.  Auth: HMAC-SHA256 challenge-response over the key file's text; traffic itself
 * is not encrypted (meant for a home LAN or an SSH tunnel). */
#ifndef CUDALM_REMOTE_CUH
#define CUDALM_REMOTE_CUH
#include "remote.h"
#ifdef _WIN32
typedef void *RmPC;
static HRESULT (WINAPI *rm_pc_new)(COORD, HANDLE, HANDLE, DWORD, RmPC *);
static HRESULT (WINAPI *rm_pc_size)(RmPC, COORD);
static void (WINAPI *rm_pc_close)(RmPC);
typedef struct Rs { char name[33], exe[64]; RmPC pc; HANDLE in_w, out_r, proc, rd; DWORD pid, code; CRITICAL_SECTION cs; SK cli;
    int cols, rows, alive; time_t t0; struct Rs *next; } Rs;
static Rs *g_rm_sess; static CRITICAL_SECTION g_rm_cs; static char g_rm_key[256]; static size_t g_rm_kn; static char g_rm_exe[1024];

/* build order of a cudalm<NN><x>.exe name (cudalm23a.exe > cudalm22z.exe); 0 for anything else (cudalm22z_86.exe, cudalm_cpu.exe) */
static int rm_ver(const char *f) {
    return strlen(f) == 13 && !_strnicmp(f, "cudalm", 6) && isdigit((unsigned char)f[6]) && isdigit((unsigned char)f[7]) &&
           isalpha((unsigned char)f[8]) && !_stricmp(f + 9, ".exe") ? ((f[6] - '0') * 10 + f[7] - '0') * 26 + tolower(f[8]) - 'a' + 1 : 0;
}
/* the exe a new session runs: --exe if given, else the newest cudalm<NN><x>.exe next to the server (22v+: older builds lack the
 * pseudo-console stdio fix), else the server itself. So a new build is picked up by the next session without a server restart. */
static void rm_pick(char *out, size_t n) {
    char pat[1100]; WIN32_FIND_DATAA fd; int best = 594 - 1;   /* 594 = 22v */
    if (*g_rm_exe) { snprintf(out, n, "%s", g_rm_exe); return; }
    GetModuleFileNameA(NULL, out, (DWORD)n);
    snprintf(pat, sizeof pat, "%s\\cudalm*.exe", exe_dir());
    HANDLE h = FindFirstFileA(pat, &fd); if (h == INVALID_HANDLE_VALUE) return;
    do { int v = rm_ver(fd.cFileName); if (v > best) { best = v; snprintf(out, n, "%s\\%s", exe_dir(), fd.cFileName); } } while (FindNextFileA(h, &fd));
    FindClose(h);
}

static int rm_rand(unsigned char *p, ULONG n) {
    HMODULE h = LoadLibraryA("advapi32.dll"); BOOLEAN (WINAPI *rg)(void *, ULONG) = NULL;
    if (h) *(FARPROC *)&rg = GetProcAddress(h, "SystemFunction036");
    return rg && rg(p, n);
}
static int rm_send(SK s, int t, const void *p, uint32_t n) {
    unsigned char h[5]; rm_hdr(h, t, n);
    if (net_send(s, (const char *)h, 5) != 5) return 0;
    for (uint32_t q = 0; q < n;) { int k = net_send(s, (const char *)p + q, (int)(n - q)); if (k <= 0) return 0; q += (uint32_t)k; }
    return 1;
}
static int rm_recvn(SK s, void *b, uint32_t n) {
    for (uint32_t q = 0; q < n;) { int k = net_recv(s, (char *)b + q, (int)(n - q)); if (k <= 0) return 0; q += (uint32_t)k; }
    return 1;
}
static int rm_frame(SK s, int *t, unsigned char **p, uint32_t *n, uint32_t max) {
    unsigned char h[5]; *p = NULL;
    if (!rm_recvn(s, h, 5)) return 0;
    *t = h[0]; *n = rm_u32(h + 1); if (*n > max) return 0;
    *p = (unsigned char *)malloc(*n + 1); if (!*p) return 0;
    if (!rm_recvn(s, *p, *n)) { free(*p); *p = NULL; return 0; }
    (*p)[*n] = 0; return 1;
}
static void rm_text(SK s, int t, const char *m) { rm_send(s, t, m, (uint32_t)strlen(m)); }
static void rm_tmo(SK s, int rcv, int snd) { DWORD a = (DWORD)rcv, b = (DWORD)snd; W.sopt(s, 0xffff, 0x1006, (const char *)&a, 4); W.sopt(s, 0xffff, 0x1005, (const char *)&b, 4); }
static void rm_log(const char *fmt, ...) {
    char ts[32]; time_t t = time(NULL); strftime(ts, sizeof ts, "%m-%d %H:%M:%S", localtime(&t));
    va_list ap; va_start(ap, fmt); printf("%s [remote] ", ts); vprintf(fmt, ap); printf("\n"); va_end(ap); fflush(stdout);
}
static void rs_resize(Rs *s, int cols, int rows, int repaint) {
    COORD c = {(SHORT)cols, (SHORT)rows};
    if (repaint) { COORD d = {(SHORT)cols, (SHORT)(rows > 5 ? rows - 1 : rows + 1)}; rm_pc_size(s->pc, d); Sleep(60); }  /* forces a full repaint */
    rm_pc_size(s->pc, c); s->cols = cols; s->rows = rows;
}
static DWORD WINAPI rs_reader(void *u) {      /* console output -> the attached client (dropped while detached) */
    Rs *s = (Rs *)u; char *b = (char *)malloc(1 << 16); DWORD n;
    while (ReadFile(s->out_r, b, 1 << 16, &n, NULL) && n) {
        EnterCriticalSection(&s->cs);
        if (s->cli != NET_BAD && !rm_send(s->cli, RM_OUT, b, n)) s->cli = NET_BAD;   /* its handler sees the dead socket and closes it */
        LeaveCriticalSection(&s->cs);
    }
    free(b); return 0;
}
static DWORD WINAPI rs_watch(void *u) {       /* TUI exited: close the console, tell the client, free the handles */
    Rs *s = (Rs *)u; char m[120];
    WaitForSingleObject(s->proc, INFINITE); GetExitCodeProcess(s->proc, &s->code);
    EnterCriticalSection(&s->cs); s->alive = 0; LeaveCriticalSection(&s->cs);
    rm_pc_close(s->pc); WaitForSingleObject(s->rd, 5000);
    snprintf(m, sizeof m, "session '%s' ended (cudalm exited with code %lu)", s->name, (unsigned long)s->code);
    EnterCriticalSection(&s->cs); if (s->cli != NET_BAD) rm_text(s->cli, RM_EXIT, m); LeaveCriticalSection(&s->cs);
    rm_log("%s", m);
    CloseHandle(s->in_w); CloseHandle(s->out_r); CloseHandle(s->proc); CloseHandle(s->rd);
    return 0;
}
/* In a session's TUI (CUDALM_REMOTE_CHILD set by rs_new): use the pseudo console for stdio even when the server's own stdio
 * was redirected (inherited handles would win otherwise). Inheritable, so the commands the TUI runs get it too. */
static void rm_child_stdio(void) {
    if (!getenv("CUDALM_REMOTE_CHILD")) return;
    SetEnvironmentVariableA("CUDALM_REMOTE_CHILD", NULL); _putenv("CUDALM_REMOTE_CHILD=");
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE i = CreateFileA("CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    HANDLE o = CreateFileA("CONOUT$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    if (i == INVALID_HANDLE_VALUE || o == INVALID_HANDLE_VALUE) return;
    if (!freopen("CONIN$", "r", stdin) || !freopen("CONOUT$", "w", stdout) || !freopen("CONOUT$", "w", stderr)) return;
    SetStdHandle(STD_INPUT_HANDLE, i); SetStdHandle(STD_OUTPUT_HANDLE, o); SetStdHandle(STD_ERROR_HANDLE, o);  /* after freopen: its CONOUT$ is write-only, GetConsoleMode needs read */
}
static Rs *rs_find(const char *name) { for (Rs *s = g_rm_sess; s; s = s->next) if (s->alive && !strcmp(s->name, name)) return s; return NULL; }
static Rs *rs_new(const char *name, int cols, int rows, char *err, size_t en) {   /* caller holds g_rm_cs */
    HANDLE ir, iw, orr, ow; RmPC pc; COORD c = {(SHORT)cols, (SHORT)rows};
    if (!CreatePipe(&ir, &iw, NULL, 0)) { snprintf(err, en, "CreatePipe failed (%lu)", GetLastError()); return NULL; }
    if (!CreatePipe(&orr, &ow, NULL, 0)) { snprintf(err, en, "CreatePipe failed (%lu)", GetLastError()); CloseHandle(ir); CloseHandle(iw); return NULL; }
    HRESULT hr = rm_pc_new(c, ir, ow, 0, &pc);
    CloseHandle(ir); CloseHandle(ow);
    if (hr != S_OK) { snprintf(err, en, "CreatePseudoConsole failed (0x%08lx)", (unsigned long)hr); CloseHandle(iw); CloseHandle(orr); return NULL; }
    STARTUPINFOEXA si; ZeroMemory(&si, sizeof si); si.StartupInfo.cb = sizeof si; SIZE_T as = 0;
    InitializeProcThreadAttributeList(NULL, 1, 0, &as);
    si.lpAttributeList = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(as);
    InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &as);
    UpdateProcThreadAttribute(si.lpAttributeList, 0, 0x00020016 /* PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE */, pc, sizeof pc, NULL, NULL);
    char exe[1024], cmd[1100]; rm_pick(exe, sizeof exe); snprintf(cmd, sizeof cmd, "\"%s\"", exe);
    SetEnvironmentVariableA("CUDALM_REMOTE_CHILD", "1");                    /* only rs_new spawns, under g_rm_cs */
    PROCESS_INFORMATION pi; BOOL ok = CreateProcessA(NULL, cmd, NULL, NULL, FALSE, EXTENDED_STARTUPINFO_PRESENT, NULL, exe_dir(), &si.StartupInfo, &pi);
    SetEnvironmentVariableA("CUDALM_REMOTE_CHILD", NULL);
    DeleteProcThreadAttributeList(si.lpAttributeList); free(si.lpAttributeList);
    if (!ok) { snprintf(err, en, "CreateProcess failed (%lu)", GetLastError()); rm_pc_close(pc); CloseHandle(iw); CloseHandle(orr); return NULL; }
    CloseHandle(pi.hThread);
    Rs *s = (Rs *)calloc(1, sizeof *s);
    const char *eb = strrchr(exe, '\\'); snprintf(s->exe, sizeof s->exe, "%s", eb ? eb + 1 : exe);
    snprintf(s->name, sizeof s->name, "%s", name); s->pc = pc; s->in_w = iw; s->out_r = orr; s->proc = pi.hProcess; s->pid = pi.dwProcessId;
    s->cli = NET_BAD; s->cols = cols; s->rows = rows; s->alive = 1; s->t0 = time(NULL); InitializeCriticalSection(&s->cs);
    s->rd = CreateThread(NULL, 0, rs_reader, s, 0, NULL); CloseHandle(CreateThread(NULL, 0, rs_watch, s, 0, NULL));
    s->next = g_rm_sess; g_rm_sess = s;            /* entries are never freed (a few hundred bytes per session ever started) */
    return s;
}
static void rm_conn(void *u) {
    SK cs = (SK)(uintptr_t)u; unsigned char ch[15 + 32], mac[32], *p = NULL; uint32_t n; int t; char name[33], err[200];
    memcpy(ch, RM_MAGIC, 15);
    if (!rm_rand(ch + 15, 32)) { net_close(cs); return; }
    rm_tmo(cs, 15000, 15000);
    if (!rm_send(cs, RM_CHAL, ch, sizeof ch) || !rm_frame(cs, &t, &p, &n, 200) || t != RM_HELLO || n < 38) goto out;
    {   unsigned char *m = (unsigned char *)malloc(n); memcpy(m, ch + 15, 32); memcpy(m + 32, p + 32, n - 32);
        rm_hmac(g_rm_key, g_rm_kn, m, n, mac); free(m); }
    if (!rm_ct_eq(mac, p, 32)) { rm_log("rejected a client: wrong key"); Sleep(1000); rm_text(cs, RM_EXIT, "authentication failed: the key file differs from the server's"); goto out; }
    {   int cols = p[32] | p[33] << 8, rows = p[34] | p[35] << 8, fl = p[36]; size_t nl = n - 37;
        if (!rm_name_ok((const char *)p + 37, nl)) { rm_text(cs, RM_EXIT, "bad session name (1-32 of a-z A-Z 0-9 . _ -)"); goto out; }
        memcpy(name, p + 37, nl); name[nl] = 0;
        cols = cols < 20 ? 20 : cols > 1000 ? 1000 : cols; rows = rows < 5 ? 5 : rows > 500 ? 500 : rows;
        free(p); p = NULL;
        if (fl & RMF_LIST) {
            SBuf o = {0}; char ln[200]; int k = 0; time_t now = time(NULL);
            EnterCriticalSection(&g_rm_cs);
            for (Rs *s = g_rm_sess; s; s = s->next) if (s->alive) {
                char ts[16]; strftime(ts, sizeof ts, "%m-%d %H:%M", localtime(&s->t0));
                snprintf(ln, sizeof ln, "  %-16s pid %-6lu since %s (%.1f h)  %dx%d  %s  %s\n", s->name, (unsigned long)s->pid, ts, difftime(now, s->t0) / 3600,
                         s->cols, s->rows, s->cli != NET_BAD ? "attached" : "detached", s->exe); sb_str(&o, ln); k++; }
            LeaveCriticalSection(&g_rm_cs);
            if (!k) sb_str(&o, "  (no sessions)\n");
            { char ex[1024]; rm_pick(ex, sizeof ex); const char *b = strrchr(ex, '\\'); snprintf(ln, sizeof ln, "  new sessions run %s\n", b ? b + 1 : ex); sb_str(&o, ln); }
            rm_send(cs, RM_LIST, o.p, (uint32_t)o.n); free(o.p); goto out;
        }
        EnterCriticalSection(&g_rm_cs); Rs *s = rs_find(name); int fresh = 0;
        if (fl & RMF_KILL) {
            if (s) TerminateProcess(s->proc, 1);
            LeaveCriticalSection(&g_rm_cs);
            snprintf(err, sizeof err, s ? "session '%s' killed" : "no session '%s'", name); rm_log("%s", err); rm_text(cs, RM_MSG, err); goto out;
        }
        if (!s) { s = rs_new(name, cols, rows, err, sizeof err); fresh = 1; }
        LeaveCriticalSection(&g_rm_cs);
        if (!s) { rm_log("cannot start session '%s': %s", name, err); rm_text(cs, RM_EXIT, err); goto out; }
        rm_tmo(cs, 60000, 10000);                                  /* the client pings every 15 s */
        EnterCriticalSection(&s->cs);
        if (s->cli != NET_BAD) { rm_text(s->cli, RM_EXIT, "detached: this session was attached from another client"); }
        s->cli = cs;
        LeaveCriticalSection(&s->cs);
        rs_resize(s, cols, rows, !fresh);
        rm_log("%s session '%s' (%dx%d, pid %lu, %s)", fresh ? "started" : "attached to", name, cols, rows, (unsigned long)s->pid, s->exe);
        while (rm_frame(cs, &t, &p, &n, RM_MAXF)) {
            if (t == RM_IN) { EnterCriticalSection(&s->cs); DWORD w; if (s->alive) WriteFile(s->in_w, p, n, &w, NULL); LeaveCriticalSection(&s->cs); }
            else if (t == RM_SIZE && n >= 4) { int c = p[0] | p[1] << 8, r = p[2] | p[3] << 8;
                if (c >= 20 && c <= 1000 && r >= 5 && r <= 500 && s->alive) rs_resize(s, c, r, 0); }
            free(p); p = NULL;
        }
        EnterCriticalSection(&s->cs); int was = s->cli == cs; if (was) s->cli = NET_BAD; LeaveCriticalSection(&s->cs);
        if (was && s->alive) rm_log("detached from session '%s'", name);
    }
out:
    free(p); net_close(cs);
}
static int cmd_remote(int argc, char **argv) {
    const char *bind = "0.0.0.0", *kfa = NULL; int port = RM_PORT, newkey = 0; char kf[1100];
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--port") && v) { port = atoi(v); i++; } else if (!strcmp(a, "--bind") && v) { bind = v; i++; }
        else if (!strcmp(a, "--key-file") && v) { kfa = v; i++; } else if (!strcmp(a, "--new-key")) newkey = 1;
        else if (!strcmp(a, "--exe") && v) { if (strcmp(v, "self")) snprintf(g_rm_exe, sizeof g_rm_exe, "%s", v); else GetModuleFileNameA(NULL, g_rm_exe, sizeof g_rm_exe); i++; }
        else { fprintf(stderr,
            "usage: cudalm remote [--port %d] [--bind 0.0.0.0|<ip>] [--key-file <f>] [--exe <path>|self]   serve the TUI to tools/cudalmrc clients\n"
            "       cudalm remote --new-key [--key-file <f>]   write a random key (default <cudalm folder>/remote.key) and exit\n"
            "  Copy the key file to the client machine (cudalmrc looks for ~/.cudalm/remote.key). Each client session runs its own\n"
            "  TUI and survives disconnects; stopping this server closes them all (like closing their console windows).\n"
            "  A new session runs the newest cudalm<NN><x>.exe in the server's folder (so new builds need no server restart);\n"
            "  --exe pins one build, --exe self the server's own.\n", RM_PORT);
            return 1; }
    }
    if (kfa) snprintf(kf, sizeof kf, "%s", kfa); else snprintf(kf, sizeof kf, "%s" PSEP "remote.key", exe_dir());
    if (newkey) {
        unsigned char r[32]; char fp[9]; FILE *f;
        if (!rm_rand(r, 32)) { fprintf(stderr, "[remote] no system random source\n"); return 1; }
        if (!(f = fopen(kf, "wb"))) { perror(kf); return 1; }
        for (int i = 0; i < 32; i++) fprintf(f, "%02x", r[i]);
        fprintf(f, "\n"); fclose(f);
        g_rm_kn = rm_key_load(kf, g_rm_key, sizeof g_rm_key); rm_key_fp(g_rm_key, g_rm_kn, fp);
        printf("[remote] wrote a new key to %s (fingerprint %s); copy that file to each client\n", kf, fp); return 0;
    }
    if (!(g_rm_kn = rm_key_load(kf, g_rm_key, sizeof g_rm_key))) { fprintf(stderr, "[remote] no key in %s (make one: cudalm remote --new-key)\n", kf); return 1; }
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    *(FARPROC *)&rm_pc_new = GetProcAddress(k32, "CreatePseudoConsole"); *(FARPROC *)&rm_pc_size = GetProcAddress(k32, "ResizePseudoConsole");
    *(FARPROC *)&rm_pc_close = GetProcAddress(k32, "ClosePseudoConsole");
    if (!rm_pc_new || !rm_pc_size || !rm_pc_close) { fprintf(stderr, "[remote] needs Windows 10 1809 or later (ConPTY)\n"); return 1; }
    net_init(); InitializeCriticalSection(&g_rm_cs);
    fflush(stdout); fflush(stderr);       /* the CRT keeps its own copies: the server's own logging is unaffected */
    SetStdHandle(STD_INPUT_HANDLE, NULL); SetStdHandle(STD_OUTPUT_HANDLE, NULL); SetStdHandle(STD_ERROR_HANDLE, NULL);   /* else sessions inherit a redirected server's stdio */
    unsigned q[4];
    if (sscanf(bind, "%u.%u.%u.%u", q, q + 1, q + 2, q + 3) != 4 || port < 1 || port > 65535) { fprintf(stderr, "[remote] bad --bind %s / --port %d\n", bind, port); return 1; }
    SK ls;   /* the port can be held for a while by another program's outgoing connection when the dynamic port range covers it */
    for (int w = 0; (ls = net_listen(bind, port)) == NET_BAD; w++) {
        if (!w) rm_log("cannot listen on %s:%d (in use?); retrying every 10 s", bind, port);
        Sleep(10000);
    }
    char fp[9]; rm_key_fp(g_rm_key, g_rm_kn, fp);
    char ex[1024]; rm_pick(ex, sizeof ex);
    rm_log("listening on %s:%d | key %s (fingerprint %s) | %s %s | stopping this server closes every session", bind, port, kf, fp,
           *g_rm_exe ? "sessions run" : "sessions run the newest build, now", ex);
    for (;;) { SK cs = net_accept(ls); if (cs == NET_BAD) { Sleep(100); continue; } nt_thread(rm_conn, (void *)(uintptr_t)cs); }
}
#else
static void rm_child_stdio(void) {}
static int cmd_remote(int argc, char **argv) { (void)argc; (void)argv; fprintf(stderr, "cudalm remote: the server needs Windows (ConPTY) for now; the client tools/cudalmrc.c builds anywhere\n"); return 1; }
#endif
#endif
