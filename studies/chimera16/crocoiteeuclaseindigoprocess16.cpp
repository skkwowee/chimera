// Uniformization over (survivor mask, last gun shooter).
// Iterate masks upward so a transfer cannot jump twice in one discrete step.
#include <algorithm>
#include <cmath>
struct State { double p[11]; };
struct Row { double self[11]; int mark[11]; };
static int bit(int i) {return __builtin_ctz(unsigned(i));}
static int alternate(int s, int j) {
    for(int t=1;t<=5;t++) {
        int k=j/5*5+(j+t)%5;
        if(s&(1<<k)) return k;
    }
    return j;
}
extern "C" int resolve(int n, int sham, const double* rate, const int* roster, const int* killer, double* out) {
    State v[1024], sum[1024];
    Row rows[1024];
    int masks[1024];
    for(int z=0;z<n;z++,out+=38) {
        int live=roster[z], focus=killer[z];
        if(live<1 || live>=1024 || focus<0 || focus>=10 || !(live&(1<<focus))) return 1;
        int count=0;
        for(int s=live;s;s=(s-1)&live) {
            masks[count++]=s;
            v[s]={};
            for(int j=0;j<10;j++) rows[s].mark[j]=sham ? alternate(s,j) : j;
            rows[s].mark[10]=10;
        }
        std::reverse(masks,masks+count);
        v[live].p[10]=1;
        for(int h=0;h<4;h++,rate+=200) {
            // Store actual last shooter even in the control. Rotate only the hazard modifier.
            double edge[10][10][4]={};
            for(int i=0;i<10;i++) for(int j=0;j<5;j++)
                for(int k=0;k<4;k++) edge[i][(1-i/5)*5+j][k]=rate[(5*i+j)*4+k];
            double scale=0;
            for(int l=0;l<count;l++) {
                int s=masks[l];
                double base=0, shift[11]={};
                for(int a=s;a;a&=a-1) {
                    int i=bit(a);
                    for(int b=s&(i<5 ? 992 : 31);b;b&=b-1) {
                        int j=bit(b);
                        const double *e=edge[i][j];
                        if(s==live) base+=e[0];
                        else {
                            base+=e[1];
                            shift[i]+=e[2]-e[1];
                            shift[j]+=e[3]-e[1];
                        }
                    }
                }
                Row &r=rows[s];
                for(int k=0;k<11;k++) {
                    r.self[k]=base+shift[r.mark[k]];
                    scale=std::max(scale,r.self[k]);
                }
                sum[s]={};
            }
            if(!(scale>=0 && scale<120)) return 2;
            if(scale==0) {
                if(h) out[34+h]=out[33+h];
                continue;
            }
            double inv=1/scale;
            for(int l=0;l<count;l++) for(double &a:rows[masks[l]].self) a=std::max(0.,1-a*inv);
            double w=std::exp(-scale),cdf=0;
            for(int k=0;k<320;k++) {
                cdf+=w;
                bool done=cdf>=1-1e-11;
                for(int l=0;l<count;l++) {
                    int s=masks[l];
                    State &x=v[s];
                    double mass=0;
                    for(int j=0;j<11;j++) mass+=x.p[j];
                    if(mass==0) continue;
                    for(int j=0;j<11;j++) sum[s].p[j]+=w*x.p[j];
                    if(done || !(s&31) || !(s>>5)) continue;
                    Row &r=rows[s];
                    double marked[11]={};
                    for(int j=0;j<11;j++) marked[r.mark[j]]+=x.p[j];
                    bool second=__builtin_popcount(live^s)==1;
                    for(int a=s;a;a&=a-1) {
                        int i=bit(a);
                        State &dest=v[s^(1<<i)];
                        for(int b=s&(i<5 ? 992 : 31);b;b&=b-1) {
                            int j=bit(b);
                            const double *e=edge[i][j];
                            double base=e[s==live ? 0 : 1];
                            double flow=mass*base+marked[i]*(e[2]-base)+marked[j]*(e[3]-base);
                            dest.p[j]+=std::max(0.,flow)*inv;
                            if(second) {
                                // Probability of reaching this discrete jump under the Poisson clock.
                                out[31]+=(1-cdf)*inv*x.p[i]*e[r.mark[i]==i ? 2 : 1];
                                out[32]+=(1-cdf)*inv*x.p[j]*e[r.mark[j]==j ? 3 : 1];
                                out[33]+=(1-cdf)*inv*flow;
                            }
                        }
                    }
                    for(int j=0;j<11;j++) x.p[j]*=r.self[j];
                }
                if(done) break;
                w*=scale/(k+1);
            }
            if(cdf<1-1e-10) return 3;
            for(int l=0;l<count;l++) {
                int s=masks[l];
                v[s]=sum[s];
                if(!(s&(1<<focus))) for(double p:v[s].p) out[34+h]+=p;
            }
        }
        for(int l=0;l<count;l++) {
            int s=masks[l], dead=live^s;
            double mass=0;
            for(double p:v[s].p) mass+=p;
            int a=__builtin_popcount(dead&31), b=__builtin_popcount(dead>>5);
            out[15+b-a]+=mass;
            out[21+std::min(2,a+b)]+=mass;
            if(a && b) out[24]+=mass;
            out[25+std::min(5,a+b)]+=mass;
            for(int m=dead;m;m&=m-1) out[bit(m)]+=mass;
        }
    }
    return 0;
}
