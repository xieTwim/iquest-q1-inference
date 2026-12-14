#pragma once
#ifdef __CUDACC__
#define APEX_HD __host__ __device__
#else
#define APEX_HD
#endif
namespace apex::rt {
APEX_HD constexpr bool fits_short(int base,int q) {
    return q>=1 && q<=16 && base>=0 && base+q<=2048;
}
struct Pool {
    int cap, group;
    constexpr bool fused() const {return cap>=12 && cap<=32;}
};
constexpr Pool decode_pool(int batch,int q,int cap,int req) {
    if(batch<=0 || batch*q>16 || batch*q<2) return {};
    if(req) return q<2 ? Pool{} : Pool{req,q};
    return {cap,0};
}
constexpr bool use_g64(bool enabled,bool e1,bool had,int rows,bool needs_mid) {
    return enabled && e1 && !had && rows>0 && rows<=16 && !needs_mid;
}
constexpr bool use_splitk(bool enabled,bool e1,bool had,bool g64,int rows,int inner) {
    return enabled && e1 && !had && !g64 && rows>0 && rows<=24 && (inner==384 || inner==192);
}
constexpr bool use_c176(int world,int rows,int cap,bool had,bool g64,bool split) {
    return world==4 && rows==8 && !cap && !had && !g64 && !split;
}
constexpr int tile_width(int n) { return n<=24?24:((n+31)/32)*32; }
constexpr int graph_id(int batch,int width,bool fast=false) {
    if(batch>0) return (fast?19:0)+batch;
    if(width==24) return batch?3:0;
    return 4+2*(width/32-1)-batch;
}
constexpr int next_active(int current,const unsigned char* skip) {
    int next=current+1;
    while(next<88 && skip[next]) ++next;
    return next;
}
}
#undef APEX_HD
