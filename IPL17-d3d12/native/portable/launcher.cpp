#define NOMINMAX
#include <windows.h>
#include <filesystem>
#include <cstdio>
#include <string>

// Keep graphics imports in the workers. Older systems may not load a D3D12
// executable at all. Never replay jobs after any codec or stream error.
static DWORD run(const std::filesystem::path& exe) {
    STARTUPINFOW si{};
    si.cb=sizeof(si);
    PROCESS_INFORMATION child{};
    std::wstring cmd=GetCommandLineW();
    if(!CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&si,&child))
        return GetLastError()==ERROR_FILE_NOT_FOUND?ERROR_MOD_NOT_FOUND:1;
    CloseHandle(child.hThread);
    WaitForSingleObject(child.hProcess,INFINITE);
    DWORD code=1;
    GetExitCodeProcess(child.hProcess,&code);
    CloseHandle(child.hProcess);
    return code;
}

int wmain() {
    wchar_t self[32768];
    if(!GetModuleFileNameW(nullptr,self,32768)) return 1;
    auto dir=std::filesystem::path(self).parent_path();
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOOPENFILEERRORBOX);
    DWORD code=run(dir/L"ipl17-d12.exe");
    if(code==12 || code==ERROR_MOD_NOT_FOUND || code==0xc0000135u || code==0xc0000139u) {
        fprintf(stderr,"D3D12 unavailable, selecting D3D11\n");
        code=run(dir/L"ipl17-d11.exe");
    }
    return int(code);
}
