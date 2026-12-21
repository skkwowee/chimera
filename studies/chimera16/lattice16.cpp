// Forward partition and reverse derivatives for disjoint opposing pairs.
// A bit in a mask marks a CT already paired. Each T either skips or
// joins one unused CT. Consecutive lanes are independent replay clocks.
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
constexpr int lanes = 32;
using Layer = double[32][lanes];

inline int size(int mask) { return __builtin_popcount(static_cast<unsigned>(mask)); }

void block(const double* odds, const double* scale, double* prob,
           double* count, double* log_z) {
    alignas(64) Layer states[6] = {}, back[2] = {};
    std::fill_n(states[0][0], lanes, 1.0);
    for (int i=0; i<5; ++i) {
        for (int m=0; m<32; ++m) {
            if (size(m)>i) continue;
            for (int l=0; l<lanes; ++l) states[i+1][m][l] += states[i][m][l];
            for (int j=0; j<5; ++j) {
                if (m & (1<<j)) continue;
                const int k=m | (1<<j);
                const double* w=odds+(5*i+j)*lanes;
                for (int l=0; l<lanes; ++l) states[i+1][k][l] += w[l]*states[i][m][l];
            }
        }
    }
    alignas(64) double z[lanes]={};
    for (int m=0; m<32; ++m) {
        const int n=size(m);
        for (int l=0; l<lanes; ++l) {
            const double v=states[5][m][l]*scale[n];
            count[n*lanes+l]+=v;
            z[l]+=v;
        }
    }
    for (int l=0; l<lanes; ++l) {
        log_z[l]=std::log(z[l]);
        z[l]=1.0/z[l];
    }
    for (int k=0; k<6; ++k)
        for (int l=0; l<lanes; ++l) count[k*lanes+l]*=z[l];
    for (int m=0; m<32; ++m)
        for (int l=0; l<lanes; ++l) back[1][m][l]=scale[size(m)]*z[l];
    for (int i=4; i>=0; --i) {
        Layer& lower=back[i%2];
        Layer& upper=back[(i+1)%2];
        for (int m=0; m<32; ++m) {
            if (size(m)>i) continue;
            std::copy_n(upper[m],lanes,lower[m]);
            for (int j=0; j<5; ++j) {
                if (m & (1<<j)) continue;
                const int k=m | (1<<j);
                const int offset=(5*i+j)*lanes;
                for (int l=0; l<lanes; ++l) {
                    const double v=upper[k][l]*odds[offset+l];
                    lower[m][l]+=v;
                    prob[offset+l]+=states[i][m][l]*v;
                }
            }
        }
    }
}
} // namespace

extern "C" void pairs(std::size_t n,const double* odds,const double* scale,
                      double* prob,double* count,double* log_z) {
    for (std::size_t k=0; k<n; k+=lanes)
        block(odds+25*k,scale,prob+25*k,count+6*k,log_z+k);
}
