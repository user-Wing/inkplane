#include <windows.h>
const signed char* priorModel(){
    const auto file=GetModuleHandleW(nullptr);
    auto id=FindResourceW(file,MAKEINTRESOURCEW(341),MAKEINTRESOURCEW(10));
    if (!id || SizeofResource(file,id)!=65536*16+12288) return nullptr;
    return static_cast<const signed char*>(LockResource(LoadResource(file,id)));
}
