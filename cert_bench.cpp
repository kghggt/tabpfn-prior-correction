// Timing kernel for small rational design intervals. Caller supplies the sorted
// partition counts. Common denominator <=1000, P+N<=1000. Each linear factor
// <=5e8, quadratic coefficient <=5e17. Four-factor comparisons fit in 256 bits.
#include <boost/multiprecision/cpp_int.hpp>
#include <vector>
#include <cmath>
#include <cstdint>
#include <array>
using U=uint64_t;
using H=unsigned __int128;
using X=boost::multiprecision::uint256_t;
using Vec=std::array<U,3>;
struct Score {Vec n,d;};
struct Gap {H n,d;};
static inline bool lessgap(Gap a,Gap b){return X(a.n)*b.d<X(b.n)*a.d;}
static inline bool prefer(const double*c,int i,int j){return std::abs(c[i]-.5)<std::abs(c[j]-.5);}
static inline H coeff(const Vec&a,const Vec&b,int k){
 H x=0;
 for(int i=std::max(k-2,0);i<=std::min(k,2);++i)x+=H(a[i])*b[k-i];
 return x;
}
// mode 0: endpoint relaxation. mode 1: exact certificate. mode 2: dense grid.
extern "C" int bench(int mode,int m,const int*tp,const int*fp,const double*c,int l,int h,int den,const double*grid){
 if(m<2||l<=0||l>=h||h>=den||den>1000||tp[0]<1||fp[0]<1||tp[0]>1000||fp[0]>1000||tp[0]+fp[0]>1000)return -2;
 U P=tp[0],N=fp[0];
 for(int i=0;i<m;++i)if(tp[i]<0||fp[i]<0||U(tp[i])>P||U(fp[i])>N)return -2;
 if(mode==2){
   std::vector<double> gap(m),out(m),t(m),f(m);
   for(int i=0;i<m;++i){t[i]=double(tp[i])/P;f[i]=double(fp[i])/N;}
   for(int j=0;j<=256;++j){
     double p=grid[j],high=0;
     for(int i=0;i<m;++i){
       double a=p*t[i],b=(1-p)*f[i];
       out[i]=a/(p+a+b)+(1-p-b)/(2-p-a-b);
       high=std::max(high,out[i]);
     }
     for(int i=0;i<m;++i)gap[i]=std::max(gap[i],high-out[i]);
   }
   auto best=*std::min_element(gap.begin(),gap.end());int pos=-1;
   for(int i=0;i<m;++i)if(gap[i]<=best+1e-12&&(pos<0||prefer(c,i,pos)))pos=i;
   return pos;
 }
 std::vector<Score> s(m);
 int top[3]={0,0,0};
 for(int i=0;i<m;++i){
   U a=U(l)*tp[i]*N,b=U(den-l)*(N-fp[i])*P;
   U u=U(l)*P*N+a+U(den-l)*fp[i]*P,v=2*den*P*N-u;
   U A=U(h)*tp[i]*N,B=U(den-h)*(N-fp[i])*P;
   U w=U(h)*P*N+A+U(den-h)*fp[i]*P,z=2*den*P*N-w;
   s[i]={{a*v+b*u,a*z+A*v+b*w+B*u,A*z+B*w},{u*v,u*z+w*v,w*z}};
   for(int j:{0,2}){
     auto& best=s[top[j]];
     if(H(s[i].n[j])*best.d[j]>H(best.n[j])*s[i].d[j])top[j]=i;
   }
 }
 Gap best{2,1};int pos=0;
 for(int i=0;i<m;++i){
   Gap g{0,1};
   for(int j:{0,2}){
     auto& p=s[top[j]];
     Gap loss{H(p.n[j])*s[i].d[j]-H(s[i].n[j])*p.d[j],H(p.d[j])*s[i].d[j]};
     if(lessgap(g,loss))g=loss;
   }
   if(lessgap(g,best)||(!lessgap(best,g)&&prefer(c,i,pos))){best=g;pos=i;}
 }
 if(mode==0)return pos;
 auto& e=s[pos];
 for(auto& v:s)for(int k=1;k<4;++k){
   H a=coeff(v.n,e.d,k),b=coeff(e.n,v.d,k);
   if(a>b&&X(a-b)*best.d>X(best.n)*coeff(v.d,e.d,k))return -1;
 }
 return pos;
}
