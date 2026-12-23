// Uniformization of live rosters. The first casualty state remembers the
// shooter until the next transition. Subsequent states merge by dead subset.
#include <algorithm>
#include <cmath>
struct Edges {
    int count;
    int next[50];
    double p[50];
    double total;
    void add(int dest, double risk) {
        if (risk <= 0) return;
        next[count] = dest;
        p[count++] = risk;
        total += risk;
    }
};
extern "C" int evolve(int n, const double* rates, const int* live, const double* boost,
                      double first, double second, double later, double* out) {
    Edges edge[1074];
    int ids[1074];
    for (int row=0;row<n;++row,rates+=200,boost+=50,out+=1024) {
        const int roster=live[row];
        if (roster<1 || roster>1023) return 1;
        // Descending number of casualties permits an in-place single step.
        int count=0;
        for (int d=roster;d;d=(d-1)&roster)
            if (__builtin_popcount(unsigned(d))>=2) ids[count++]=d;
        const int multi=count;
        for (int i=0;i<10;++i) if (roster&(1<<i))
            for (int j=0;j<5;++j) if (roster&(1<<(j+(i<5?5:0))))
                ids[count++]=1024+i*5+j;
        ids[count++]=0;
        double v[1074]={};
        v[0]=1;
        for (int h=0;h<4;++h) {
            double scale=0;
            const double* r=rates+50*h;
            double sums[10][32]={};
            for (int i=0;i<10;++i)
                for (int m=1;m<32;++m)
                    sums[i][m]=sums[i][m&(m-1)]+r[5*i+__builtin_ctz(unsigned(m))];
            for (int a=0;a<count;++a) {
                int s=ids[a];
                auto& e=edge[s];
                e.count=0;
                e.total=0;
                if (s==0) {
                    for (int t=multi;t<count-1;++t)
                        e.add(ids[t],first*r[ids[t]-1024]);
                } else {
                    bool tagged=s>=1024;
                    int pair=s-1024;
                    int dead=tagged ? (1<<(pair/5)) : s;
                    int killer=tagged ? pair%5+(pair/5<5?5:0) : -1;
                    int alive=roster^dead;
                    for (int m=alive;m;m&=m-1) {
                        int i=__builtin_ctz(unsigned(m));
                        double rate=sums[i][i<5 ? alive>>5 : alive&31];
                        rate *= tagged ? second : later;
                        if (i==killer) rate *= boost[pair];
                        e.add(dead|(1<<i),rate);
                    }
                }
                scale=std::max(scale,e.total);
            }
            if (!std::isfinite(scale) || scale>100) return 2;
            if (scale==0) continue;
            double sum[1074]={};
            double w=std::exp(-scale),cdf=0;
            for (int k=0;k<256;++k) {
                cdf+=w;
                for (int a=0;a<count;++a) {
                    int s=ids[a];
                    if (!v[s]) continue;
                    sum[s]+=w*v[s];
                    if (cdf>=1-1e-12) continue;
                    auto& e=edge[s];
                    double weight=v[s]/scale;
                    for (int j=0;j<e.count;++j)
                        v[e.next[j]]+=weight*e.p[j];
                    v[s]*=std::max(0.,1-e.total/scale);
                }
                if (cdf>=1-1e-12) break;
                w*=scale/(k+1);
            }
            if (cdf<1-1e-10) return 3;
            for (int a=0;a<count;++a) v[ids[a]]=sum[ids[a]];
        }
        for (int a=0;a<count;++a) {
            int s=ids[a];
            out[s>=1024 ? (1<<((s-1024)/5)) : s]+=v[s];
        }
    }
    return 0;
}
