

#pragma once
#include "core.cuh"
namespace grad::design {

__global__ void linearContactForwardK(const real* logits,const real* upper,const real* w,
    real* contact,real* partial,int pairs,int bins) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=pairs)return;
  real mx=-INFINITY;for(int b=0;b<bins;++b)mx=fmax(mx,logits[(size_t)p*bins+b]);
  real z=0,c=0;
  for(int b=0;b<bins;++b){real e=exp(logits[(size_t)p*bins+b]-mx);z+=e;if(upper[b]<8)c+=e;}
  contact[p]=c/z;partial[p]=w[p]*(c/z);
}

__global__ void linearContactBackwardK(const real* logits,const real* upper,const real* w,
    const real* contact,real* dlogits,int pairs,int bins) {
  size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)pairs*bins)return;
  int p=(int)(i/bins),b=(int)(i%bins);
  real mx=-INFINITY;for(int k=0;k<bins;++k)mx=fmax(mx,logits[(size_t)p*bins+k]);
  real z=0;for(int k=0;k<bins;++k)z+=exp(logits[(size_t)p*bins+k]-mx);
  real prob=exp(logits[i]-mx)/z;
  dlogits[i]=w[p]*prob*((upper[b]<8?real(1):real(0))-contact[p]);
}

__global__ void scatterTemplateFeaturesK(const int* index,const real* value,real* dense,
    int pairs,int K,int width) {
  size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;if(i>=(size_t)pairs*K)return;
  int column=index[i];if(column<0||column>=width)return;
  dense[(i/K)*(size_t)width+column]=value[i];
}

__global__ void contactMapsK(const real* x,const real* mids,real* maps,int n,int bins,real cutoffInter=21,real cutoffIntra=14) {
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n*n)return;
 real mx=-INFINITY;for(int b=0;b<bins;++b)mx=fmax(mx,x[p*bins+b]);
 real z=0;for(int b=0;b<bins;++b)z+=exp(x[p*bins+b]-mx);
 real lz=mx+log(z);
 for(int c=0;c<3;++c){real cutoff=c==0?cutoffIntra:(c==1?cutoffInter:6),cm=-INFINITY;
  for(int b=0;b<bins;++b)if(mids[b]<cutoff)cm=fmax(cm,x[p*bins+b]);
  real cz=0,ex=0;for(int b=0;b<bins;++b)if(mids[b]<cutoff){real e=exp(x[p*bins+b]-cm);cz+=e;ex+=e*x[p*bins+b];}
  maps[c*n*n+p]=c==2?-log(exp(cm+log(cz)-lz)+real(1e-8)):lz-ex/cz;
 }
}

__global__ void selectContactsK(const real* maps,const unsigned char* bm,const unsigned char* tm,
 real* weights,real* rows,int n,bool perPos,real wi,real wa,real wh,int ki,int ka) {
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;
 int nb=0,nt=0,nh=0;for(int j=0;j<n;++j){nb+=bm[j]!=0;nt+=tm[j]!=0;if(j+3<n&&bm[j]&&bm[j+3])++nh;}
 real value=0;
 for(int c=0;c<3;++c)for(int j=0;j<n;++j)weights[c*n*n+r*n+j]=0;
 for(int c=0;c<2;++c){bool active=c==0?bm[r]:(perPos?bm[r]:tm[r]);if(!active)continue;
  int count=0;for(int j=0;j<n;++j){bool valid=c==0?(bm[j]&&abs(r-j)>=9):(perPos?tm[j]:bm[j]);count+=valid;}
  int k=min(count,c==0?ka:ki);if(k==0)continue;
  real w=(c==0?wa:wi)/(real(k)*(real(c==0?nb:(perPos?nb:nt))+real(1e-8)));
  for(int t=0;t<k;++t){real best=INFINITY;int idx=-1;
   for(int j=0;j<n;++j){bool valid=c==0?(bm[j]&&abs(r-j)>=9):(perPos?tm[j]:bm[j]);int p=c*n*n+r*n+j;

    if(valid&&weights[p]==0&&maps[p]<best){best=maps[p];idx=j;}}
   if(idx>=0){weights[c*n*n+r*n+idx]=1;value+=w*best;}
  }
  for(int j=0;j<n;++j)weights[c*n*n+r*n+j]*=w;
 }
 if(r+3<n&&bm[r]&&bm[r+3]){real w=wh/(real(nh)+real(1e-8));weights[2*n*n+r*n+r+3]=w;value+=w*maps[2*n*n+r*n+r+3];}
 rows[r]=value;
}
__global__ void contactBackwardK(const real* x,const real* mids,const real* maps,const real* weights,real* dx,int n,int bins,real cutoffInter=21,real cutoffIntra=14) {
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n*n)return;
 real mx=-INFINITY;for(int b=0;b<bins;++b)mx=fmax(mx,x[p*bins+b]);
 real z=0;for(int b=0;b<bins;++b)z+=exp(x[p*bins+b]-mx);real lz=mx+log(z);
 for(int b=0;b<bins;++b)dx[p*bins+b]=0;
 for(int c=0;c<3;++c){real w=weights[c*n*n+p];if(w==0)continue;real cutoff=c==0?cutoffIntra:(c==1?cutoffInter:6),cm=-INFINITY;
  for(int b=0;b<bins;++b)if(mids[b]<cutoff)cm=fmax(cm,x[p*bins+b]);
  real cz=0;for(int b=0;b<bins;++b)if(mids[b]<cutoff)cz+=exp(x[p*bins+b]-cm);
  real prob=exp(cm+log(cz)-lz);
  for(int b=0;b<bins;++b){real lp=x[p*bins+b]-lz,px=exp(lp),q=mids[b]<cutoff?exp(x[p*bins+b]-cm)/cz:0;
   real g=c==2?(prob/(prob+real(1e-8)))*(px-q):px-q-q*(lp+maps[c*n*n+p]);dx[p*bins+b]+=w*g;
  }
 }
}
}
