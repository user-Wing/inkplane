#include <windows.h>
const signed char* priorModel(){
    const auto file=GetModuleHandleW(nullptr);
    auto id=FindResourceW(file,MAKEINTRESOURCEW(341),MAKEINTRESOURCEW(10));
    if (!id || SizeofResource(file,id)!=65536*16+12288) return nullptr;
    return static_cast<const signed char*>(LockResource(LoadResource(file,id)));
}

unsigned char* mapR5(const char* name,size_t bytes){
    HANDLE mapping=OpenFileMappingA(FILE_MAP_WRITE,FALSE,name);
    if (!mapping) return nullptr;
    auto* data=static_cast<unsigned char*>(MapViewOfFile(mapping,FILE_MAP_WRITE,0,0,bytes));
    CloseHandle(mapping);
    return data;
}
void unmapR5(unsigned char* data){UnmapViewOfFile(data);}
