
#include "design_loss.cuh"
#include <fstream>
using namespace grad;
template<class T> T* load(const std::string& path,size_t n) {
 std::vector<T> x(n);std::ifstream f(path,std::ios::binary);
 if(!f.read((char*)x.data(),n*sizeof(T)))throw std::runtime_error("short input "+path);
 T* p;GK(cudaMalloc(&p,n*sizeof(T)));GK(cudaMemcpy(p,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));return p;
}
void dump(const std::string& path,real* p,size_t n){std::vector<real>x(n);GK(cudaMemcpy(x.data(),p,n*sizeof(real),cudaMemcpyDeviceToHost));std::ofstream f(path,std::ios::binary);f.write((char*)x.data(),n*sizeof(real));}
int main(int argc,char**argv){
 if(argc!=2)return 2;const std::string d=argv[1];const int n=24,bins=64;
 auto x=load<real>(d+"/logits.bin",n*n*bins),mids=load<real>(d+"/mids.bin",bins);
 auto bm=load<unsigned char>(d+"/bm.bin",n),tm=load<unsigned char>(d+"/tm.bin",n);
 real *maps,*weights,*rows,*dx;GK(cudaMalloc(&maps,3*n*n*sizeof(real)));GK(cudaMalloc(&weights,3*n*n*sizeof(real)));GK(cudaMalloc(&rows,n*sizeof(real)));GK(cudaMalloc(&dx,n*n*bins*sizeof(real)));
 for(int per=0;per<2;++per)for(int zero=0;zero<2;++zero){
  design::contactMapsK<<<blocks(n*n),256>>>(x,mids,maps,n,bins);
  design::selectContactsK<<<1,32>>>(maps,bm,tm,weights,rows,n,per,zero?0:1,zero?0:.5,-.15,2,4);
  design::contactBackwardK<<<blocks(n*n),256>>>(x,mids,maps,weights,dx,n,bins);
  GK(cudaGetLastError());GK(cudaDeviceSynchronize());std::string pre=d+"/p"+std::to_string(per)+"z"+std::to_string(zero);
  dump(pre+"-rows.bin",rows,n);dump(pre+"-grad.bin",dx,n*n*bins);
 }return 0;
}
