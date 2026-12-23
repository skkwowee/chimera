// Piecewise constant pure death process, normalized by uniformization.
// Iterate upward: removal reaches a smaller mask already processed this step.
// After death one the tags hold shooter slots. At death two they become
// trade, repeat, other opposite-side and other same-side. Maintain those
// classes through all later deaths; expose aggregate terminal counts.
#include <algorithm>
#include <cmath>
struct State { double p, tag[5]; };
struct Row { double rate[10], self; };
static inline int bit(int i) { return __builtin_ctz(unsigned(i)); }
extern "C" int partition(int n, int bins, const double* rates, const int* rosters,
#ifdef CH16_RESPONDER
                         const int* killers,
#endif
                         double* out) {
    State v[1024], sum[1024];
    Row trans[1024];
    int masks[1024];
    for(int sample=0;sample<n;sample++) {
        const int live=rosters[sample];
        if(live<1 || live>=1024) return 1;
        int count=0;
        for(int s=live;s;s=(s-1)&live) {
            masks[count++]=s;
            v[s]={};
        }
        std::reverse(masks,masks+count);
        v[live].p=1;
        for(int h=0;h<bins;h++,rates+=50) {
            double scale=0, table[10][32]={};
            for(int i=0;i<10;i++) {
                for(int j=0;j<5;j++) {
                    scale+=rates[i*5+j];
                }
                for(int j=1;j<32;j++) table[i][j]=table[i][j&(j-1)]+rates[i*5+bit(j)];
            }
            if(!(scale>=0 && scale<100)) return 2;
            if(scale==0) continue;
            const double inv=1/scale;
            for(int l=0;l<count;l++) {
                int s=masks[l];
                Row &t=trans[s];
                double total=0;
                for(int m=s;m;m&=m-1) {
                    int i=bit(m);
                    int rivals=i<5 ? s>>5 : s&31;
                    double intensity=table[i][rivals];
                    total+=(t.rate[i]=intensity*inv);
                }
                if(total>1+1e-10) return 3;
                t.self=std::max(0.,1-total);
                sum[s]={};
            }
            double w=std::exp(-scale), cdf=0;
            for(int k=0;k<256;k++) {
                cdf+=w;
                bool done=cdf>1-1e-11;
                for(int l=0;l<count;l++) {
                    int s=masks[l];
                    State &x=v[s];
                    if(x.p==0) continue;
                    sum[s].p+=w*x.p;
                    int depth=__builtin_popcount(unsigned(live^s));
                    bool tagged=depth>0;
                    if(tagged) for(int j=0;j<5;j++) sum[s].tag[j]+=w*x.tag[j];
                    const Row &t=trans[s];
                    if(done || t.self==1) continue;
                    for(int m=s;m;m&=m-1) {
                        int i=bit(m);
                        double pr=t.rate[i];
                        if(!pr) continue;
                        State &a=v[s^(1<<i)];
                        a.p+=pr*x.p;
#ifdef CH16_RESPONDER
                        // Retain the responding slot only if the landmark killer falls first.
                        if(depth>0) {
                            for(int j=0;j<5;j++) a.tag[j]+=pr*x.tag[j];
                        } else if(i==killers[sample]) {
                            for(int j=0;j<5;j++) {
                                if(s&(1<<(5*(1-i/5)+j)))a.tag[j]+=x.p*inv*rates[5*i+j];
                            }
                        }
#else
                        if(depth>=2) {
                            for(int j=0;j<4;j++) a.tag[j]+=pr*x.tag[j];
                        } else if(depth==0) {
                            for(int j=0;j<5;j++) {
                                if(s&(1<<(5*(1-i/5)+j)))a.tag[j]+=x.p*inv*rates[5*i+j];
                            }
                        } else if(i/5!=bit(live^s)/5) {
                            a.tag[0]+=pr*x.tag[i%5];
                            a.tag[2]+=pr*std::max(0.,x.p-x.tag[i%5]);
                        } else {
                            double repeated=0;
                            for(int j=0;j<5;j++)repeated+=x.tag[j]*inv*rates[5*i+j];
                            a.tag[1]+=repeated;
                            a.tag[3]+=std::max(0.,pr*x.p-repeated);
                        }
#endif
                    }
                    x.p*=t.self;
                    if(tagged) for(double &q:x.tag) q*=t.self;
                }
                if(done) break;
                w*=scale/(k+1);
            }
            if(cdf<1-1e-10) return 4;
            for(int l=0;l<count;l++) {
                int s=masks[l];
                v[s]=sum[s];
            }
        }
        for(int l=0;l<count;l++) {
            int s=masks[l], dead=live^s;
            double p=v[s].p;
            if(!p) continue;
            int a=__builtin_popcount(dead&31), b=__builtin_popcount(dead>>5);
            for(int k=0;k<6;k++) {
#ifdef CH16_RESPONDER
                double z=k<5?v[s].tag[k]:p;
                if(k==5) for(double q:v[s].tag) z-=q;
#else
                double z=a+b<2 ? (k==a+b?p:0.) : (k>=2?v[s].tag[k-2]:0.);
#endif
                if(z<=0) continue;
#ifdef CH16_BY_COUNT
                // Keep each death indicator conditional on the terminal score.
                double* dest=out+(36*k+6*a+b)*11;
                dest[0]+=z;
                for(int m=dead;m;m&=m-1)dest[1+bit(m)]+=z;
#else
                out[k*46+6*a+b]+=z;
                for(int m=dead;m;m&=m-1)out[k*46+36+bit(m)]+=z;
#endif
            }
        }
#ifdef CH16_BY_COUNT
        out+=6*36*11;
#else
        out+=6*46;
#endif
    }
    return 0;
}
