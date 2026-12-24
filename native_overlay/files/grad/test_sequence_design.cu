
#include "sequence_design.cuh"
#include <fstream>
using namespace grad;
template<class T> T* load(const std::string& path,size_t n) {
 std::vector<T> x(n);std::ifstream f(path,std::ios::binary);
 if(!f.read((char*)x.data(),n*sizeof(T)))throw std::runtime_error("short input "+path);
 T* p;GK(cudaMalloc(&p,n*sizeof(T)));GK(cudaMemcpy(p,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));return p;
}
void dump(const std::string& path,real* p,size_t n){std::vector<real>x(n);GK(cudaMemcpy(x.data(),p,n*sizeof(real),cudaMemcpyDeviceToHost));std::ofstream f(path,std::ios::binary);f.write((char*)x.data(),n*sizeof(real));}
int main(int argc,char**argv){
 if(argc!=2){fprintf(stderr,"usage: test-sequence-design FIXTURE_DIR\n");return 2;}
 const std::string d=argv[1];const int n=5,C=37;
 auto base=load<real>(d+"/base.bin",n*C),logits=load<real>(d+"/logits.bin",n*20),omit=load<real>(d+"/omit.bin",20);
 auto profile=load<real>(d+"/profile.bin",n*31),wr=load<real>(d+"/wr.bin",31*C),wp=load<real>(d+"/wp.bin",32*C),dy=load<real>(d+"/dy.bin",n*C);
 auto aa=load<int>(d+"/aa.bin",n);auto mask=load<unsigned char>(d+"/mask.bin",n);
 real *soft,*pseudo,*out,*dp,*dl;GK(cudaMalloc(&soft,n*20*sizeof(real)));GK(cudaMalloc(&pseudo,n*20*sizeof(real)));GK(cudaMalloc(&out,n*C*sizeof(real)));GK(cudaMalloc(&dp,n*20*sizeof(real)));GK(cudaMalloc(&dl,n*20*sizeof(real)));
 const real stages[][4]={{1,1,0,2},{.3,.7,0,2},{1,.2,1,2},{0,1,0,1}};
 for(int profileMode=0;profileMode<2;++profileMode)for(int s=0;s<4;++s){
  real os=stages[s][0],temp=stages[s][1],oh=stages[s][2],alpha=stages[s][3];
  design::pseudoForwardK<<<1,32>>>(logits,omit,soft,pseudo,n,alpha,temp,os,oh);
  design::boltzSoftDeltaK<<<1,256>>>(base,pseudo,aa,profile,mask,wr,wp,out,n,C,profileMode);
  design::boltzSoftBackwardK<<<1,256>>>(dy,mask,wr,wp,dp,n,C,profileMode);
  design::pseudoBackwardK<<<1,32>>>(soft,dp,nullptr,mask,dl,n,alpha,temp,os,oh);
  GK(cudaGetLastError());GK(cudaDeviceSynchronize());
  std::string prefix=d+"/p"+std::to_string(profileMode)+"s"+std::to_string(s);
  dump(prefix+"-out.bin",out,n*C);dump(prefix+"-grad.bin",dl,n*20);
 }
 dump(d+"/wr-after.bin",wr,31*C);dump(d+"/wp-after.bin",wp,32*C);
 puts("sequence bridge completed; compare outputs with the independent JAX oracle");
}
