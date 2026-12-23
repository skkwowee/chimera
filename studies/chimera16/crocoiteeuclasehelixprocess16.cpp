// Piecewise constant pure death process, normalized by uniformization.
// Iterate upward: removal reaches a smaller mask already processed this step.
// The five tags track probability mass by who returned the landmark kill.
#include <algorithm>
#include <cmath>
struct State { double p, tag[5]; };
struct Row { double rate[10], self; };
static inline int bit(int i) { return __builtin_ctz(unsigned(i)); }
extern "C" int propagate_rosters(int n, int bins, const double* rates, const double* later, const int* rosters,
                         const int* killers, double* out, double* deaths) {
    State v[1024], sum[1024];
    Row trans[1024];
    int masks[1024];
    for(int sample=0;sample<n;sample++) {
        const int live=rosters[sample], killer=killers[sample];
        if(live<1 || live>=1024 || killer<0 || killer>=10 || !(live&(1<<killer))) return 1;
        int count=0;
        for(int s=live;s;s=(s-1)&live) {
            masks[count++]=s;
            v[s]={};
        }
        std::reverse(masks,masks+count);
        v[live].p=1;
        for(int h=0;h<bins;h++,rates+=50,later+=50) {
            double scale=0, after=0, table[10][32]={};
            for(int i=0;i<10;i++) {
                for(int j=0;j<5;j++) {
                    scale+=rates[i*5+j];
                    after+=later[i*5+j];
                }
                for(int j=1;j<32;j++) table[i][j]=table[i][j&(j-1)]+later[i*5+bit(j)];
            }
            scale=std::max(scale,after);
            if(!(scale>=0 && scale<100)) return 2;
            if(scale==0) {
                if(h) out[35+h]=out[34+h];
                continue;
            }
            const double inv=1/scale;
            for(int l=0;l<count;l++) {
                int s=masks[l];
                Row &t=trans[s];
                double total=0;
                for(int m=s;m;m&=m-1) {
                    int i=bit(m);
                    int rivals=i<5 ? s>>5 : s&31;
                    double intensity=table[i][rivals];
                    if(s==live) {
                        intensity=0;
                        for(int r=rivals;r;r&=r-1) intensity+=rates[5*i+bit(r)];
                    }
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
                    bool tagged=!(s&(1<<killer));
                    if(tagged) for(int j=0;j<5;j++) sum[s].tag[j]+=w*x.tag[j];
                    const Row &t=trans[s];
                    if(done || t.self==1) continue;
                    for(int m=s;m;m&=m-1) {
                        int i=bit(m);
                        double pr=t.rate[i];
                        if(!pr) continue;
                        State &a=v[s^(1<<i)];
                        a.p+=pr*x.p;
                        if(tagged) {
                            for(int j=0;j<5;j++) a.tag[j]+=pr*x.tag[j];
                        } else if(i==killer) {
                            for(int r=killer<5 ? s>>5 : s&31;r;r&=r-1) {
                                int j=bit(r);
                                a.tag[j]+=x.p*inv*(s==live ? rates : later)[5*killer+j];
                            }
                        }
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
                if(!(s&(1<<killer))) out[35+h]+=v[s].p;
            }
        }
        for(int l=0;l<count;l++) {
            int s=masks[l], dead=live^s;
            double p=v[s].p;
            if(!p) continue;
            int a=__builtin_popcount(dead&31), b=__builtin_popcount(dead>>5);
            if(deaths) deaths[1024*sample+dead]=p;
            out[15+b-a]+=p;
            out[31+std::min(2,a+b)]+=p;
            if(a && b) out[34]+=p;
            for(int m=dead;m;m&=m-1) out[bit(m)]+=p;
            for(int j=0;j<5;j++) {
                out[21+j]+=v[s].tag[j];
                if(dead&(1<<(j+(killer<5 ? 5 : 0)))) out[26+j]+=v[s].tag[j];
            }
        }
        out+=35+bins;
    }
    return 0;
}
extern "C" int propagate(int n, int bins, const double* rates, const double* later, const int* rosters,
                         const int* killers, double* out) {
    return propagate_rosters(n,bins,rates,later,rosters,killers,out,nullptr);
}
