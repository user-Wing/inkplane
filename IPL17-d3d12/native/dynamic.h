#pragma once

// The full model pack stores the largest schedule. Keep its slot assignments, weight
// layouts and tile offsets. Every scale divides a 256-aligned canvas exactly.
static std::vector<Pass> tensorSchedule(const std::vector<Pass>& full,UINT w,UINT h,UINT channels) {
    UINT width=(w+255)&~255u,height=(h+255)&~255u;
    std::vector<Pass> result;
    result.reserve(full.size());
    for(auto op:full) {
        auto a=op.args;
        UINT oldW=a[0],oldH=a[1];
        a[0]=width*oldW/3840;
        a[1]=height*oldH/2304;
        UINT pixels=a[0]*a[1];
        switch(op.kernel) {
        case 0:
            if(a[6]>=pixels) continue;
#ifdef IPL_LINALG
            // The 60x36 context weights are planar even when the new count
            // happens to be divisible by the matrix tile size.
            if(!matrixPass(op)) a[13]=1;
#endif
            a[7]=std::min(a[7],pixels-a[6]);
            op.groupsX=(a[7]+31)/32;
            break;
        case 1:
            a[7]=pixels*a[2];
            op.groupsX=(a[5]&1024)?pixels/64:(pixels+127)/128;
            break;
        case 2: case 3: case 4:
            a[8]=oldW;
            a[3]=oldH;
            a[7]=pixels*a[2];
            op.groupsX=(pixels+127)/128;
            break;
        case 5: case 16:
            a[7]=pixels*a[2];
            op.groupsX=(pixels+127)/128;
            break;
        case 6: case 7:
            a[7]=pixels;
            op.groupsX=op.kernel==6?pixels:(pixels+127)/128;
            break;
        case 8:
            a[7]=(w*h*channels+1)/2;
            if(a[6]>=a[7]) continue;
            a[10]=0;
            a[11]=w; a[12]=h; a[13]=channels;
            op.groupsX=(std::min(128u*32768,a[7]-a[6])+127)/128;
            break;
        case 15:
            a[7]=pixels;
            if(a[2]==3) { a[10]=w; a[11]=h; a[12]=channels; }
            break;
        }
        result.push_back(op);
    }
    return result;
}
