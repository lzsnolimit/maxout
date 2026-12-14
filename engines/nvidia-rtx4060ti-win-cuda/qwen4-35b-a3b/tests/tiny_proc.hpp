#pragma once
// Child process helper of the tiny-model tests: runs a command line, returns the exit code and the text that the
// child wrote to stdout and stderr. Standard C++ and the C run time only.

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace qwen4::tiny {

struct ProcResult {
    bool started = false;
    int exit_code = -1;
    std::string out;   // stdout and stderr of the child, in the order of the writes
};

using EnvList = std::vector<std::pair<std::string, std::string>>;

inline void set_env_var(const std::string& name, const char* value) {
#ifdef _WIN32
    _putenv_s(name.c_str(), value ? value : "");   // an empty value removes the variable
#else
    if (value) setenv(name.c_str(), value, 1); else unsetenv(name.c_str());
#endif
}

// Runs `exe` with `args`. The variables of `env` are set for the child only (the parent has them for the time of
// the call). An argument must not have a double quote.
inline ProcResult run_process(const std::string& exe, const std::vector<std::string>& args, const EnvList& env = {}) {
    ProcResult r;
    std::string cmd = "\"" + exe + "\"";
    for (const std::string& a : args) {
        const bool plain = !a.empty() && a.find_first_of(" \t&|<>^()%") == std::string::npos;
        cmd += plain ? (" " + a) : (" \"" + a + "\"");
    }
    cmd += " 2>&1";
    for (const auto& kv : env) set_env_var(kv.first, kv.second.c_str());
    std::fflush(stdout);
#ifdef _WIN32
    // cmd.exe removes the first and the last quote of the line: one more pair keeps the quotes of the program path.
    const std::string line = "\"" + cmd + "\"";
    FILE* p = _popen(line.c_str(), "r");
#else
    FILE* p = popen(cmd.c_str(), "r");
#endif
    if (p) {
        r.started = true;
        char buf[4096];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) r.out.append(buf, n);
#ifdef _WIN32
        r.exit_code = _pclose(p);
#else
        const int st = pclose(p);
        r.exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
    }
    for (const auto& kv : env) set_env_var(kv.first, nullptr);
    return r;
}

inline std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::string cur;
    for (char c : text) {
        if (c == '\n') { lines.push_back(cur); cur.clear(); }
        else if (c != '\r') cur += c;
    }
    if (!cur.empty()) lines.push_back(cur);
    return lines;
}

}  // namespace qwen4::tiny
