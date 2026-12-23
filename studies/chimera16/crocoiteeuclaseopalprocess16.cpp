// Sum paths in descending live mask order. Each transition removes one
// player, hence its destination is processed later. Output needs zero fill.
#include <cmath>
#include <algorithm>
extern "C" int unfold(int n,const int* roster,const double* weights,double* out) {
    for(int q=0;q<n;q++,weights+=51,out+=1026) {
        int start=roster[q];
        if(start<=0 || start>=1024) return 1;
        double mass[1024]={}, first[10][10]={};
        mass[start]=1.;
        for(int s=start;s;s=(s-1)&start) {
            if(mass[s]==0) continue;
            int dead=start^s;
            int depth=__builtin_popcount(unsigned(dead));
            double stop=std::exp(weights[50]*std::min(3,depth));
            double sum=stop, incoming[10]={}, outgoing[10]={};
            for(int u=0;u<10;u++) if(s&(1<<u)) {
                for(int k=0;k<5;k++){
                    int v=5*(1-u/5)+k;
                    if(!(s&(1<<v))) continue;
                    double z=weights[5*u+k];
                    if(!(z>=0 && std::isfinite(z)))return 2;
                    incoming[u]+=z;
                    outgoing[v]+=z;
                    sum+=z;
                }
            }
            out[dead]=mass[s]*stop/sum;
            for(int u=0;u<10;u++) if(s&(1<<u)) {
                mass[s^(1<<u)]+=mass[s]*incoming[u]/sum;
                if(depth==0) for(int k=0;k<5;k++) {
                    int v=5*(1-u/5)+k;
                    if(s&(1<<v))first[u][v]=weights[5*u+k]/sum;
                }
                if(depth==1) {
                    int i=__builtin_ctz(unsigned(dead));
                    out[1024]+=first[i][u]*incoming[u]/sum;
                    out[1025]+=first[i][u]*outgoing[u]/sum;
                }
            }
        }
    }
    return 0;
}
