#pragma once
#include "core.cuh"
namespace grad::design {
constexpr int AA = 20;

__global__ void boltzSoftDeltaK(const real* base, const real* pseudo,
    const int* aatype, const real* profile, const unsigned char* mask,
    const real* wRes, const real* wProf, real* out, int n, int C,
    bool replaceProfile, int vocabOffset = 0, int vocabSize = AA) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n*C) return;
  int t = i/C, c = i%C;
  real v = base[i];
  if (mask[t]) {
    int a = aatype[t];
    if (a >= 0 && a < 31) v -= wRes[a*C+c];
    for (int k=0;k<vocabSize;++k) v += pseudo[t*AA+k]*wRes[(vocabOffset+k)*C+c];
    if (replaceProfile) {
      for (int k=0;k<31;++k) v -= profile[t*31+k]*wProf[k*C+c];
      for (int k=0;k<vocabSize;++k) v += pseudo[t*AA+k]*wProf[(vocabOffset+k)*C+c];
    }
  }
  out[i]=v;
}

__global__ void boltzSoftBackwardK(const real* dout,const unsigned char* mask,
    const real* wRes,const real* wProf,real* dpseudo,int n,int C,bool replaceProfile,
    int vocabOffset = 0, int vocabSize = AA) {
  size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i >= (size_t)n*AA)return;
  int t=i/AA,k=i%AA;real v=0;
  if(mask[t] && k < vocabSize) for(int c=0;c<C;++c)
    v+=dout[t*C+c]*(wRes[(vocabOffset+k)*C+c]+(replaceProfile?wProf[(vocabOffset+k)*C+c]:real(0)));
  dpseudo[i]=v;
}

__global__ void topResidueProfileK(
    const real* sequence, const unsigned char* mask, real* profile, int n, int vocabSize = AA) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n || !mask[t]) return;
  const real* row = sequence + t * AA;
  int best = 0;
  for (int a = 1; a < vocabSize; ++a) {
    if (row[a] > row[best]) best = a;
  }
  for (int a = 0; a < AA; ++a) profile[t * AA + a] = real(a == best);
}

__global__ void af3SoftForwardK(const real* base,const real* pseudo,
 const unsigned char* mask,const real* composition,real* out,int n,int C,int mode,
 const real* sequenceProfile=nullptr, int vocabOffset = 0, int vocabSize = AA) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)n*C)return;
 int t=i/C,c=i%C;real v=base[i];
 if(mask[t]) {
  if(c<31) {
   int k = c - vocabOffset;
   v = (k >= 0 && k < vocabSize) ? pseudo[t*AA+k] : real(0);
  } else if(c<62&&mode) {
   int k = (c - 31) - vocabOffset;
   v = (k < 0 || k >= vocabSize || mode==4) ? real(0) : (mode==2 ? composition[k] : (sequenceProfile?sequenceProfile:pseudo)[t*AA+k]);
  }
 }
 out[i]=v;
}
__global__ void af3SoftBackwardK(const real* dout,const unsigned char* mask,
 real* dpseudo,int n,int C,int mode, int vocabOffset = 0, int vocabSize = AA) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)n*AA)return;
 int t=i/AA,k=i%AA;
 int a = vocabOffset + k;
 dpseudo[i]=(mask[t] && k < vocabSize)?(dout[t*C+a]+((mode==1||mode==6)?dout[t*C+31+a]:real(0))):real(0);
}

__global__ void pseudoForwardK(const real* logits,const real* omit,real* soft,
    real* pseudo,int n,real alpha,real temperature,real oSoft,real oHard, int vocabSize = AA) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;
  real mx=-INFINITY;int best=0;
  for(int k=0;k<vocabSize;++k){real x=(alpha*logits[t*AA+k]-omit[k])/temperature;
    if(x>mx){mx=x;best=k;}}
  real sum=0;
  for(int k=0;k<vocabSize;++k){real x=exp((alpha*logits[t*AA+k]-omit[k])/temperature-mx);soft[t*AA+k]=x;sum+=x;}
  for(int k=0;k<AA;++k){
    if(k<vocabSize){real p=soft[t*AA+k]/sum;soft[t*AA+k]=p;
      pseudo[t*AA+k]=oHard*real(k==best)+(1-oHard)*(oSoft*p+(1-oSoft)*logits[t*AA+k]);}
    else {soft[t*AA+k]=real(0); pseudo[t*AA+k]=real(0);}
  }
}

__global__ void pseudoBackwardK(const real* soft,const real* dpseudo,const real* dsoft,
    const unsigned char* mask,real* dlogits,int n,real alpha,real temperature,
    real oSoft,real oHard, int vocabSize = AA) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n)return;
  real coeff=oHard+(1-oHard)*oSoft,mean=0;
  for(int k=0;k<vocabSize;++k)mean+=soft[t*AA+k]*(coeff*dpseudo[t*AA+k]+(dsoft?dsoft[t*AA+k]:real(0)));
  for(int k=0;k<AA;++k){int i=t*AA+k;
    if(k<vocabSize){
      real g=alpha/temperature*soft[i]*(coeff*dpseudo[i]+(dsoft?dsoft[i]:real(0))-mean)+(1-oHard)*(1-oSoft)*dpseudo[i];
      dlogits[i]=mask[t]?g:real(0);
    } else dlogits[i]=real(0);
  }
}

__global__ void msaSoftDeltaK(real* msa,const real* pseudo,const int* rows,
 const unsigned char* mask,const real* w,int n,int C,int S,bool queryOnly=false,bool truncate=false,
 int vocabOffset = 0, int vocabSize = AA) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)S*n*C)return;
 int c=i%C,t=(i/C)%n,s=i/(n*C);if(!mask[t]||(queryOnly&&s))return;
 int code=rows[s*n+t];real value=msa[i];if(code>=0&&code<32)value-=w[code*C+c];
 for(int k=0;k<vocabSize;++k){real x=pseudo[t*AA+k];value+=(truncate?trunc(x):x)*w[(vocabOffset+k)*C+c];}
 msa[i]=value;
}

__global__ void binderCompositionK(const real* pseudo,const unsigned char* mask,
                                  real* composition,int n,bool integerQuery, int vocabSize = AA) {
 int k=threadIdx.x;if(k>=AA)return;
 if(k>=vocabSize){composition[k]=real(0);return;}
 real sum=0,count=0;
 for(int t=0;t<n;++t)if(mask[t]){real v=pseudo[t*AA+k];sum+=integerQuery?trunc(v):v;count+=1;}
 composition[k]=sum/(count+real(1e-8));
}

__global__ void profileDeltaK(real* tf,const real* pseudo,const real* composition,
 const real* original,const unsigned char* mask,const real* weights,int n,int C,int mode,
 int vocabOffset = 0, int vocabSize = AA) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)n*C)return;
 int t=i/C,c=i%C;if(!mask[t]||mode==0)return;real v=0;
 for(int a=0;a<31;++a)v-=original[t*31+a]*weights[a*C+c];
 if(mode!=4)for(int k=0;k<vocabSize;++k)v+=(mode==2?composition[k]:pseudo[t*AA+k])*weights[(vocabOffset+k)*C+c];
 tf[i]+=v;
}

__global__ void msaSoftBackwardK(const real* dmsa,const unsigned char* mask,const real* weights,
 real* dpseudo,int n,int C,int S,bool queryOnly, int vocabOffset = 0, int vocabSize = AA) {
 size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)n*AA)return;
 int t=i/AA,k=i%AA;if(!mask[t] || k >= vocabSize)return;real v=0;
 for(int row=0;row<(queryOnly?1:S);++row)for(int c=0;c<C;++c)
  v+=dmsa[((size_t)row*n+t)*C+c]*weights[(vocabOffset+k)*C+c];
 dpseudo[i]+=v;
}

}
