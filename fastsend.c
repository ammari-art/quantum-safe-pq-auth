
#include <stdint.h>
#include <math.h>
static uint64_t s[4];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nx(void){uint64_t r=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return r;}
static inline double U(void){return (nx()>>11)*(1.0/9007199254740992.0);}
void send_c(uint64_t seed,long n,int nf,double ft,double ftl,double p,double pb,double bx,int k,int csma,double rto0,int maxr,
            const double*owd,double*total,double*air,unsigned char*failed){
  uint64_t z=seed; for(int i=0;i<4;i++){z+=0x9e3779b97f4a7c15ULL;uint64_t y=z;y=(y^(y>>30))*0xbf58476d1ce4e5b9ULL;y=(y^(y>>27))*0x94d049bb133111ebULL;s[i]=y^(y>>31);}
  for(long i=0;i<n;i++){ double rto=rto0; int ok=0;
    for(int a=0;a<=maxr&&!ok;a++){ double q=p; if(U()<pb){q=3*bx*p+0.02; if(q>0.6)q=0.6;} if(q<1e-9)q=1e-9;
      int fail=0; double A=0,J=0;
      for(int f=0;f<nf;f++){int u=1;while(U()<q){ if(u==k+1){fail=1;break;} u++; } A+=u*(f==nf-1?ftl:ft); if(csma)J+=u*2.24*U();}
      air[i]+=A; if(fail){total[i]+=rto;rto*=2;} else {total[i]+=A+J+owd[i];ok=1;} }
    if(!ok)failed[i]=1; } }
