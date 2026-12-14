#pragma once
DEV bool relaxable(const uint8_t* mask,int id,int state,bool post) {
    if(unsigned(id)>=V || id==0 || id==24 || id==25) return false;
    if((mask[id>>3]>>(id&7))&1) return false;
    return !state || (post && state==1);
}
DEV int phase_after(int state,int id,const uint8_t* mask) {
    if(id==24) return 0;
    if(id==25) return 1;
    if(!state || unsigned(id)>=V) return state;
    int c=mask[V/8+id];
    bool command=(c&1) || ((state&2) && (c&2));
    bool math=bool(state&4)^bool(c&4);
    if((c&8) || ((state&2) && (c&32))) math=true;
    if((c&16) || ((state&2) && (c&64))) math=false;
    return 1+2*command+4*math;
}
DEV bool accept_relaxed(const uint8_t* mask,int state,bool post,float delta,float think,
                        int target,int draft,float loss,float gap,float margin) {
    float d=state ? delta : think;
    return d>0 && loss<=d && (margin<=0 || gap<=margin)
        && relaxable(mask,target,state,post) && relaxable(mask,draft,state,post);
}
