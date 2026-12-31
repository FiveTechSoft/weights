// Nucleo piloto WSP-Lang: identico en navegador, node y Python.
// Datos simulados declarados: ley lineal oculta + ruido, RNG
// mulberry32 con semilla fija. El modelo vive episodios y
// reescribe sus 7 pesos (6 rasgos + sesgo) con ridge cerrado.
"use strict";
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;
  var t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;
  return((t^t>>>14)>>>0)/4294967296;};}
var PILOTOS={
 movilidad:{titulo:"Piloto Movilidad",salida:"Congestión del corredor",
  rasgos:["Hora punta","Lluvia","Evento","Obras","Flujo previo","Bus retrasado"],
  verdad:[0.34,0.16,0.14,0.18,0.22,0.08],sesgo:-0.10,semilla:1101,
  escena:"corredor"},
 logistica:{titulo:"Piloto Logística Portuaria",salida:"Cuello de botella del puerto",
  rasgos:["Barcos en espera","Camiones","Grúas libres","Viento","Contenedores","Turno de noche"],
  verdad:[0.30,0.24,-0.26,0.14,0.18,0.08],sesgo:0.12,semilla:2202,
  escena:"puerto"},
 agro:{titulo:"Piloto Agrotech",salida:"Necesidad de riego",
  rasgos:["Temperatura","Humedad","Sol","Viento","Suelo seco","Días sin riego"],
  verdad:[0.24,-0.22,0.20,0.10,0.28,0.16],sesgo:0.02,semilla:3303,
  escena:"invernadero"},
 gaming:{titulo:"Piloto Gaming",salida:"Presión del NPC adaptativo",
  rasgos:["Agresividad","Exploración","Precisión","Velocidad","Recursos","Riesgo"],
  verdad:[0.26,0.12,0.24,0.16,-0.14,0.18],sesgo:0.04,semilla:4404,
  escena:"mundo"}};
function clip(v){return Math.max(0,Math.min(1,v));}
function episodio(cfg,rng){var x=[],i,y=cfg.sesgo;
  for(i=0;i<6;i++){x.push(rng());y+=cfg.verdad[i]*x[i];}
  y+=(rng()-0.5)*0.06;return{x:x,y:clip(y)};}
function ridge(datos,lam){var n=7,A=[],b=[],i,j,k;
  for(i=0;i<n;i++){A.push(new Array(n).fill(0));b.push(0);}
  datos.forEach(function(d){var v=d.x.concat([1]);
    for(i=0;i<n;i++){b[i]+=v[i]*d.y;
      for(j=0;j<n;j++)A[i][j]+=v[i]*v[j];}});
  for(i=0;i<n;i++)A[i][i]+=lam;
  for(i=0;i<n;i++){var p=i;
    for(k=i+1;k<n;k++)if(Math.abs(A[k][i])>Math.abs(A[p][i]))p=k;
    var t=A[i];A[i]=A[p];A[p]=t;t=b[i];b[i]=b[p];b[p]=t;
    for(k=i+1;k<n;k++){var f=A[k][i]/A[i][i];
      for(j=i;j<n;j++)A[k][j]-=f*A[i][j];b[k]-=f*b[i];}}
  var w=new Array(n).fill(0);
  for(i=n-1;i>=0;i--){var s=b[i];
    for(j=i+1;j<n;j++)s-=A[i][j]*w[j];w[i]=s/A[i][i];}
  return w;}
function predecir(w,x){var s=w[6],i;for(i=0;i<6;i++)s+=w[i]*x[i];
  return clip(s);}
function metricas(w,datos){var media=0,ss=0,se=0,ae=0,i;
  datos.forEach(function(d){media+=d.y;});media/=datos.length;
  datos.forEach(function(d){var p=predecir(w,d.x);
    ss+=(d.y-media)*(d.y-media);se+=(d.y-p)*(d.y-p);
    ae+=Math.abs(d.y-p);});
  return{r2:1-se/ss,mae:ae/datos.length};}
function correr(clave){var cfg=PILOTOS[clave],rng=mulberry32(cfg.semilla),
  vida=[],lotes=[],i,w=new Array(7).fill(0),prev=null,dist=0;
  for(i=0;i<240;i++){vida.push(episodio(cfg,rng));
    if((i+1)%20===0){w=ridge(vida,0.001);
      if(prev){var d=0;for(var j=0;j<7;j++)d+=(w[j]-prev[j])*(w[j]-prev[j]);
        dist=Math.max(dist,Math.sqrt(d));}
      prev=w.slice();lotes.push(w.slice());}}
  var rngS=mulberry32(cfg.semilla+100000),sellado=[];
  for(i=0;i<120;i++)sellado.push(episodio(cfg,rngS));
  var rev=w.slice(1,6).concat([w[0],w[6]]);
  var cero=new Array(7).fill(0);
  var media=0;vida.forEach(function(d){media+=d.y;});media/=vida.length;
  var base=[0,0,0,0,0,0,media];
  return{clave:clave,pesos:w,revuelto:rev,distancia_lotes:dist,
    aprendiz:metricas(w,sellado),revuelto_m:metricas(rev,sellado),
    constante:metricas(cero,sellado),base:metricas(base,sellado),
    bytes:14};}
if(typeof module!=="undefined")module.exports={PILOTOS:PILOTOS,
  mulberry32:mulberry32,episodio:episodio,ridge:ridge,
  predecir:predecir,metricas:metricas,correr:correr,clip:clip};
