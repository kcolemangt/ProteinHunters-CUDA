#include "sequence_design.cuh"
#include <fstream>
using namespace grad;
template<class T>T* load(const std::string& p,size_t n){std::vector<T>x(n);std::ifstream f(p,std::ios::binary);if(!f.read((char*)x.data(),n*sizeof(T)))throw std::runtime_error("short input");T*d;GK(cudaMalloc(&d,n*sizeof(T)));GK(cudaMemcpy(d,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));return d;}
void dump(const std::string&p,real*d,size_t n){std::vector<real>x(n);GK(cudaMemcpy(x.data(),d,n*sizeof(real),cudaMemcpyDeviceToHost));std::ofstream f(p,std::ios::binary);f.write((char*)x.data(),n*sizeof(real));}
int main(int argc,char**argv){if(argc!=2)return 2;std::string d=argv[1];const int n=5,C=447;
auto base=load<real>(d+"/base.bin",n*C),pseudo=load<real>(d+"/pseudo.bin",n*20),dy=load<real>(d+"/dy.bin",n*C),mean=load<real>(d+"/mean.bin",20);auto mask=load<unsigned char>(d+"/mask.bin",n);
real*out,*dp;GK(cudaMalloc(&out,n*C*sizeof(real)));GK(cudaMalloc(&dp,n*20*sizeof(real)));
for(int mode=0;mode<5;++mode){design::af3SoftForwardK<<<blocks(n*C),256>>>(base,pseudo,mask,mean,out,n,C,mode);design::af3SoftBackwardK<<<blocks(n*20),256>>>(dy,mask,dp,n,C,mode);GK(cudaGetLastError());GK(cudaDeviceSynchronize());dump(d+"/out-"+std::to_string(mode)+".bin",out,n*C);dump(d+"/grad-"+std::to_string(mode)+".bin",dp,n*20);}}
