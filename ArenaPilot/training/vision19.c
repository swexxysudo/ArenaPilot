/* Fixed-size helpers for 368 x 652 BGR game images. Scratch belongs to
   the calling thread. All byte counts are checked before using the buffers. */
typedef unsigned char u8;
typedef unsigned int u32;
int entry(void *handle, unsigned reason, void *reserved){return 1;}
#define W 369
#define H 505
typedef struct { u32 gray, light, shade, red, blue; } Pixel;
#define BOX(k,n) ((int)(p[(n+1)*W+(n+1)].k+p[-n*W-n].k-p[(n+1)*W-n].k-p[-n*W+(n+1)].k))
#define SAT(v) ((v)>1.f?1.f:(v))
typedef struct {float x,y,value,team;} Entry;
static int inside(int x,int a,int radius) {return x>=a-radius && x<=a+radius;}

__declspec(dllexport) int scan19(const u8 *frame, int bytes, const u8 *gray, int graysize,
                       Pixel *buf,int size,Entry *out,int count){
    if (!frame || bytes!=368*652*3 || !gray || graysize!=504*368 ||
        !buf || size!=W*H*sizeof(Pixel) || !out || count!=120) return -1;
    // The top border and left edge are zero-initialized by the caller.
    for(int y=40;y<482;y++){
        Pixel acc={0};
        Pixel *row=buf+(y+1)*W;
        for(int x=26;x<340;x++){
            int i=y*368+x;
            int b=frame[i*3],g=frame[i*3+1],r=frame[i*3+2],z=gray[i];
            acc.gray+=z;
            acc.light+=(z>171)&(r>146)&(g>140)&((b>132)|((r>195)&(g>148)));
            acc.shade+=z<90;
            acc.red+=(r-g>30)&(r-b>12)&(r>63)&(2*b>g);
            acc.blue+=(b-r>29)&(g-r>16)&(g-b<10)&(b>72);
            const Pixel *top=row+x+1-W;
            row[x+1]=(Pixel){top->gray+acc.gray,top->light+acc.light,top->shade+acc.shade,
                             top->red+acc.red,top->blue+acc.blue};
        }
    }
    int total=0;
    for(int team=0;team<=1;team++){
        for(int y=49;y<473;y++){
            for(int x=35;x<331;x++){
                const Pixel *p=buf+y*W+x;
                int light=BOX(light,2);
                if (light<3 || light>21) continue;
                int shadow=BOX(shade,5);
                if (shadow<5) continue;
                float center=BOX(gray,2)/25.f,edge=(BOX(gray,5)-25*center)/96.f;
                if(center<=edge+30)continue;
                if((inside(x,94,30)||inside(x,274,30))&&(inside(y,120,14)||inside(y,423,14)))continue;
                if(inside(x,184,30)&&(inside(y,52,14)||inside(y,442,14)))continue;
                float contrast=.20f*SAT((center-edge)/100)+.24f*SAT(light/10.f)+.16f*SAT(shadow/30.25f);
                int inner=team?BOX(blue,2):BOX(red,2);
                int area=team?BOX(blue,4):BOX(red,4);
                int outer=team?BOX(blue,7):BOX(red,7);
                float ring=(area-inner)/56.f,around=(outer-area)/144.f;
                float score=.48f*ring+.15f*(ring-around)+contrast;
                if(score<.89f)continue;
                // Keep all candidates for non-maximum suppression in a
                // second pass. On a pathological frame use the Python path.
                if(total>=count)return -1;
                out[total++]=(Entry){x,y,score,team};
            }
        }
    }
    int kept=0;
    // Mark suppressed rows using the sign of the team flag plus 1.
    for(int i=0;i<total;i++){
        for(int j=0;j<total;j++){
            if(out[i].value>=out[j].value)continue;
            int t=(int)out[j].team;
            if(t<0)t=-t-1;
            if((int)out[i].team==t && inside(out[i].x,out[j].x,4) && inside(out[i].y,out[j].y,4)){
                out[i].team=-1-out[i].team;
                break;
            }
        }
    }
    int per_side[2]={0,0};
    for(int i=0;i<total;i++)if(out[i].team>=0 && per_side[(int)out[i].team]++<60)out[kept++]=out[i];
    return kept;
}
