// Copied from N159 51B: adds one tapered wide PSF per star, bilinear, to 60 arcsec.
#include <algorithm>
#include <cmath>
using namespace std;
struct Star {float x,y,m00,m01,m10,m11,flux;};
extern "C" void add(float *out,int h,int w,const float *psf,int n,const Star* cat,int count){
  const float cen=(n-1)*.5f;
  #pragma omp parallel for num_threads(6) schedule(dynamic)
  for(int k=0;k<h;k+=64){
    for(int i=0;i<count;i++){
      const Star a=cat[i];
      for(int j=max(k,int(a.y)-1970);j<min({h,k+64,int(a.y)+1971});j++){
        const float y=j-a.y;
        const float rr=60.f/.0307f;
        if(abs(y)>=rr)continue;
        float xmax=sqrt(rr*rr-y*y);
        const int lo=max(0,int(ceil(a.x-xmax))),hi=min(w,int(a.x+xmax)+1);
        const float x0=cen+y*a.m01,y0=cen+y*a.m11;
        float * __restrict dest=out+j*w;
        #pragma omp simd
        for(int u=lo;u<hi;u++){
          float x=u-a.x;
          float xp=x0+a.m00*x,yp=y0+a.m10*x;
          int ix=(int)xp,iy=(int)yp;
          float dx=xp-ix,dy=yp-iy;
          int z=ix+iy*n;
          float b=psf[z]+(psf[z+1]-psf[z])*dx;
          float c=psf[z+n]+(psf[z+1+n]-psf[z+n])*dx;
          dest[u]+=a.flux*(b+(c-b)*dy);
        }
      }
    }
  }
}
