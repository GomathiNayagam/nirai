/* Merge base calls of overlapping reads onto a backbone read (star consensus). Same rules as merge.py (gap 1.5, band +-B, partner used where >= 60% of 101 neighbouring columns agree).
   bp/pp: sample position of each called base (increasing); bq/pq: probability of A,C,G,T per base. Returns length of the merged sequence. */
#include <stdlib.h>
#include <string.h>
static int lb(const double*a,int n,double x){int l=0,h=n;while(l<h){int m=(l+h)/2;if(a[m]<x)l=m+1;else h=m;}return l;}
static int amax(const float*p){int b=0;for(int k=1;k<4;k++)if(p[k]>p[b])b=k;return b;}
static int align(const float*pa,int n,const float*pb,int m,const int*ce,int B,float gap,int*out){
  int W=2*B+1; unsigned char*mv=malloc((size_t)n*W); const float N=-1e30f; int P=W+2;
  /* score rows are padded so that index q in [-1,W] is valid */
  float*b1=malloc(sizeof(float)*(P+2)),*b2=malloc(sizeof(float)*(P+2)),*soa=malloc(sizeof(float)*4*(size_t)(m+1)),*dg=malloc(sizeof(float)*W),*up=malloc(sizeof(float)*W);
  for(int j=0;j<m;j++)for(int k=0;k<4;k++)soa[(size_t)k*m+j]=pb[4*j+k];
  float*pr=b1+1,*cu=b2+1; for(int k=-1;k<=W;k++)pr[k]=cu[k]=N; float best=N;int bi=-1,bk=-1;
  for(int i=0;i<n;i++){ int c=ce[i],pc=i?ce[i-1]:0,sh=c-pc; int k0=B-c>0?B-c:0,k1=m-c+B<W?m-c+B:W; unsigned char*M=mv+(size_t)i*W; memset(M,0,W);
    for(int k=0;k<W;k++){dg[k]=0;up[k]=N;}
    if(i>0){ int a=k0>1-sh?k0:1-sh; if(a<0)a=0; int b=k1<W+1-sh?k1:W+1-sh; for(int k=a;k<b;k++)dg[k]=pr[k+sh-1]; a=k0>-sh?k0:-sh; b=k1<W-sh?k1:W-sh; for(int k=a;k<b;k++)up[k]=pr[k+sh]; }
    for(int k=-1;k<=W;k++)cu[k]=N;
    if(k1>k0){ const float*x=pa+4*i,x0=x[0],x1=x[1],x2=x[2],x3=x[3]; const float*s0=soa+(c-B),*s1=s0+m,*s2=s1+m,*s3=s2+m;
      for(int k=k0;k<k1;k++){ float s=3.f*(x0*s0[k]+x1*s1[k]+x2*s2[k]+x3*s3[k])-2.f; int pos=dg[k]>0.f; float v=(pos?dg[k]:0.f)+s,u=up[k]-gap; unsigned char d=pos?1:4; int g=u>v; cu[k]=g?u:v; M[k]=g?2:d; }
      float l=N; for(int k=k0;k<k1;k++){ float v=cu[k]; if(l-gap>v){v=l-gap;M[k]=3;} if(v<0.f){v=0.f;M[k]=0;} if(v>best){best=v;bi=i;bk=k;} cu[k]=v;l=v; } }
    float*t=pr;pr=cu;cu=t; }
  for(int r=0;r<n;r++)out[r]=-2;
  int i=bi,k=bk,cnt=0;
  while(i>=0&&k>=0&&k<W){ int j=ce[i]-B+k; unsigned char d=mv[(size_t)i*W+k]; if(!d)break;
    if(d==1||d==4){out[i]=j;cnt++;if(d==4)break;i--;k=j-1-(ce[i]-B);} else if(d==2){out[i]=-1;if(--i<0)break;k=j-(ce[i]-B);} else k--; }
  free(mv);free(b1);free(b2);free(soa);free(dg);free(up); return cnt; }
static int cmpi(const void*a,const void*b){return *(const int*)a-*(const int*)b;}
/* refine the coarse centre line with exact 10-letter matches that occur once in the partner's search range: running median of their offsets per 128-row step */
static void refine(const float*a,int n,const float*b,int m,int*ce,int slack){
  enum{K=10,S=1<<20,ST=128}; int lo=ce[0]-slack,hi=ce[n-1]+slack+K; if(lo<0)lo=0; if(hi>m)hi=m; if(hi-lo<K||n<K)return;
  int*T=malloc(sizeof(int)*S); memset(T,0xff,sizeof(int)*S); unsigned h=0; for(int j=lo;j<hi;j++){h=((h<<2)|amax(b+4*j))&(S-1); if(j-lo>=K-1)T[h]=T[h]==-1?j-K+1:-2;}
  int nb=(n+ST-1)/ST,*of=malloc(sizeof(int)*n),*med=malloc(sizeof(int)*nb),*w=malloc(sizeof(int)*(4*ST)); for(int i=0;i<n;i++)of[i]=1<<30; h=0;
  for(int i=0;i<n;i++){h=((h<<2)|amax(a+4*i))&(S-1); int g=i-K+1; if(g>=0&&T[h]>=0){int d=T[h]-ce[g]; if(d>=-slack&&d<=slack)of[g]=d;}}
  int any=0; for(int q=0;q<nb;q++){int c=0; for(int i=(q*ST-ST<0?0:q*ST-ST);i<q*ST+2*ST&&i<n;i++)if(of[i]<(1<<30))w[c++]=of[i]; if(c>=5){qsort(w,c,sizeof(int),cmpi);med[q]=w[c/2];any=1;}else med[q]=1<<30;}
  if(any){ int l=-1; for(int q=0;q<nb;q++)if(med[q]<(1<<30)){ if(l<0)for(int r=0;r<q;r++)med[r]=med[q]; else for(int r=l+1;r<q;r++)med[r]=med[l]+(med[q]-med[l])*(r-l)/(q-l); l=q; } for(int r=l+1;r<nb;r++)med[r]=med[l];
    for(int i=0;i<n;i++){ double x=(i-ST/2.0)/ST; int q=x<0?0:(int)x; double fr=x<0?0:x-q; int r=q+1<nb?q+1:nb-1; if(q>=nb)q=nb-1; ce[i]+=(int)(med[q]+(med[r]-med[q])*fr); } }
  free(T);free(of);free(med);free(w); }
int merge_read(int n,const double*bp,const float*bq,int np,const int*plen,const double**pp,const float**pq,const double*span,int maxcov,int B,int slack,float gap,char*seq,double*mean_used){
  float*V=malloc(sizeof(float)*4*n),*ins=calloc((size_t)n*25,sizeof(float)); int*D=calloc(n,4),*cov=calloc(n,4),*ce=malloc(4*n),*o=malloc(4*n),*cs=malloc(4*(n+1)); memcpy(V,bq,sizeof(float)*4*n);
  for(int t=0;t<np;t++){ double lo=span[4*t],hi=span[4*t+1],sl=span[4*t+2],ic=span[4*t+3]; int i0=lb(bp,n,lo),i1=lb(bp,n,hi),L=i1-i0,m=plen[t]; if(L<50||m<50)continue;
    int need=0; for(int i=i0;i<i1&&!need;i++)need=cov[i]<maxcov; if(!need)continue;            /* enough partners everywhere: skip the alignment */
    const float*q=pq[t]; for(int i=0;i<L;i++)ce[i]=lb(pp[t],m,sl*bp[i0+i]+ic); if(slack)refine(bq+4*i0,L,q,m,ce,slack); if(align(bq+4*i0,L,q,m,ce,B,gap,o)<50)continue;
    cs[0]=0; for(int i=0;i<L;i++)cs[i+1]=cs[i]+(o[i]>=0&&amax(bq+4*(i0+i))==amax(q+4*o[i]));
    int last=-1; for(int i=0;i<L;i++){ int a=i-50<0?0:i-50,b=i+51>L?L:i+51,g=i0+i; if(o[i]==-2||(cs[b]-cs[a])<0.6*(b-a)||cov[g]>=maxcov)continue; cov[g]++;
      if(o[i]<0){D[g]++;continue;} for(int k=0;k<4;k++)V[4*g+k]+=q[4*o[i]+k];
      if(last>=0&&o[i]-o[last]>1&&i-last<5){ int e=o[i]<o[last]+6?o[i]:o[last]+6; for(int j=o[last]+1,r=0;j<e;j++,r++){float*z=ins+((size_t)(i0+last)*5+r)*5;for(int k=0;k<4;k++)z[k]+=q[4*j+k];z[4]+=1;} }
      last=i; } }
  int w=0; double u=0; for(int i=0;i<n;i++){ double h=(cov[i]+1)/2.0; u+=cov[i]; if(D[i]<=h)seq[w++]="ACGT"[amax(V+4*i)]; for(int r=0;r<5;r++){float*z=ins+((size_t)i*5+r)*5; if(z[4]>h)seq[w++]="ACGT"[amax(z)];} }
  *mean_used=n?u/n:0; free(V);free(ins);free(D);free(cov);free(ce);free(o);free(cs); return w; }
