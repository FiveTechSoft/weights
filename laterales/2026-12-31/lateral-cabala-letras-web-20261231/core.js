// Núcleo cabala-tora: 22 letras, guematría, geometría y pesos vivos.
// Sin red, determinista. Usado por la página y por verify.js (node).
'use strict';
const LETTERS = ['א','ב','ג','ד','ה','ו','ז','ח','ט','י','כ','ל','מ','נ','ס','ע','פ','צ','ק','ר','ש','ת'];
const NAMES = ['álef','bet','guímel','dálet','he','vav','záin','jet','tet','yod','kaf','lámed','mem','nun','sámej','áin','pe','tsadi','kof','resh','shin','tav'];
const VALUES = [1,2,3,4,5,6,7,8,9,10,20,30,40,50,60,70,80,90,100,200,300,400];
// Formas finales -> letra base
const FINAL = {'ך':'כ','ם':'מ','ן':'נ','ף':'פ','ץ':'צ'};
function normWord(w){ return [...String(w)].map(c=>FINAL[c]||c).filter(c=>LETTERS.includes(c)); }
function gematria(w){ return normWord(w).reduce((s,c)=>s+VALUES[LETTERS.indexOf(c)],0); }
// Ángulo de cada letra: álef arriba, sentido horario (como en la captura)
function angle(i){ return -Math.PI/2 + i*2*Math.PI/22; }
function point(i,r){ const a=angle(i); return [r*Math.cos(a), r*Math.sin(a)]; }
function chordLen(i,j){ const d=Math.abs(angle(i)-angle(j)); return 2*Math.sin(Math.min(d,2*Math.PI-d)/2); }
function wordGeometry(w){
  const ls=normWord(w), idx=ls.map(c=>LETTERS.indexOf(c));
  let per=0; const chords=[];
  for(let k=0;k+1<idx.length;k++){ const L=chordLen(idx[k],idx[k+1]); chords.push(L); per+=L; }
  let area=0; // área del polígono cerrado (shoelace, r=1)
  for(let k=0;k<idx.length;k++){ const [x1,y1]=point(idx[k],1),[x2,y2]=point(idx[(k+1)%idx.length],1); area+=x1*y2-x2*y1; }
  return {letters:ls, idx, gematria:gematria(w), chords, perimeter:per, area:Math.abs(area)/2};
}
// Corpus pequeño de palabras hebreas (vocabulario de la Torá), escrito a mano.
const CORPUS = ('בראשית אלהים השמים הארץ אור חושך מים רוח יום לילה שמש ירח כוכבים '+
 'אדם חוה גן עדן עץ חיים טוב רע נחש אברהם יצחק יעקב ישראל משה אהרן '+
 'תורה מצוה שבת שלום אהבה חסד אמת צדק משפט חכמה בינה דעת לב נפש '+
 'מלך עם ארץ עיר בית מקדש כהן נביא דבר קול שם פנים יד עין פה '+
 'לחם יין שמן דבש חלב בשר דג עוף בהמה סוס כלב אריה זאב כבש '+
 'הר נהר ים מדבר שדה כרם גפן תאנה רימון חטה שעורה זהב כסף נחשת ברזל '+
 'חמה לבנה כוכב בקר ערב צהרים חצות שנה חדש שבוע מועד פסח סכות '+
 'ברכה קללה חטא עון כפרה תשובה תפלה שיר מזמור הללויה אמן סלה '+
 'משפחה אב אם בן בת אח אחות סבא סבתא ילד ילדה איש אשה חבר שכן אורח '+
 'גוף ראש עין אזן אף שן לשון צוואר כתף אצבע רגל ברך דם עצם עור שער '+
 'דלת חלון קיר גג חדר מטבח שלחן כסא מטה ספר מכתב דיו ניר מפתח מנורה '+
 'גבינה ביצה פרי ירק תפוח ענב זית תמר אגוז שקד בצל שום מלח סוכר קמח '+
 'שעה דקה רגע שבוע עולם דור עתיד עבר הוה מחר אתמול היום תמיד לפעמים '+
 'גשם שלג ענן ברק רעם קשת אש עשן אבן חול עפר עץ פרח עלה שורש זרע '+
 'הלך בא ישב עמד ראה שמע אמר אכל שתה ישן קם רץ נפל עלה ירד פתח '+
 'סגר נתן לקח אהב שנא ידע למד כתב קרא שר רקד צחק בכה חשב זכר שכח '+
 'גדול קטן חדש ישן טוב רע יפה מכוער חזק חלש מהיר אטי חם קר רחוק קרוב '+
 'צפון דרום מזרח מערב ימין שמאל מעלה מטה פנים אחור תוך חוץ בין על').split(' ');
// Pesos vivos: matriz 22x22 de transición. Vivir una palabra reescribe
// sus pesos en forma cerrada (conteo + suavizado), sin gradiente.
function newWeights(){ return Array.from({length:22},()=>new Array(22).fill(0)); }
function liveWord(W,w){ const idx=normWord(w).map(c=>LETTERS.indexOf(c));
  for(let k=0;k+1<idx.length;k++) W[idx[k]][idx[k+1]]+=1; return idx.length-1; }
function predict(W,i){ // conteo + respaldo a frecuencia general (suma por columnas)
  const col=new Array(22).fill(0); let tot=0;
  for(let a=0;a<22;a++) for(let b=0;b<22;b++){ col[b]+=W[a][b]; tot+=W[a][b]; }
  let best=0,bv=-1;
  for(let j=0;j<22;j++){ const v=W[i][j]+0.5*(tot?col[j]/tot:0)+0.001; if(v>bv){bv=v;best=j;} }
  return best; }
function accuracy(W,words){ let hit=0,tot=0;
  for(const w of words){ const idx=normWord(w).map(c=>LETTERS.indexOf(c));
    for(let k=0;k+1<idx.length;k++){ tot++; if(predict(W,idx[k])===idx[k+1]) hit++; } }
  return {hit,tot,acc:tot?hit/tot:0}; }
// Control revuelto: permutación determinista de filas y columnas.
function shuffled(W){ const p=[...Array(22).keys()].map(i=>(i*7+3)%22);
  return p.map(i=>p.map(j=>W[i][j])); }
// Letra tapada: predecir la interior desde sus dos vecinas.
function maskedAccuracy(W,words){ let hit=0,tot=0;
  const col=new Array(22).fill(0); let T=0;
  for(let a=0;a<22;a++) for(let b=0;b<22;b++){ col[b]+=W[a][b]; T+=W[a][b]; }
  for(const w of words){ const idx=normWord(w).map(c=>LETTERS.indexOf(c));
    for(let k=1;k+1<idx.length;k++){ tot++; let best=0,bv=-1;
      for(let x=0;x<22;x++){ const v=W[idx[k-1]][x]+W[x][idx[k+1]]+0.5*(T?col[x]/T:0)+0.001;
        if(v>bv){bv=v;best=x;} }
      if(best===idx[k]) hit++; } }
  return {hit,tot,acc:tot?hit/tot:0}; }
// Palabra real frente a letras revueltas: suma de log-pesos.
function wordScore(W,idx){ let s=0; // evidencia de transiciones vividas
  for(let k=0;k+1<idx.length;k++) s+=Math.log(1+W[idx[k]][idx[k+1]]);
  return s; }
function realVsShuffled(W,words){ let hit=0,tot=0;
  let seed=20261231; const rnd=()=>{ seed=(seed*1103515245+12345)%2147483648; return seed/2147483648; };
  for(const w of words){ const idx=normWord(w).map(c=>LETTERS.indexOf(c));
    if(idx.length<3) continue;
    let perm=[...idx];
    for(let tries=0;tries<10;tries++){ perm=[...idx];
      for(let i=perm.length-1;i>0;i--){ const j=Math.floor(rnd()*(i+1)); [perm[i],perm[j]]=[perm[j],perm[i]]; }
      if(perm.join()!==idx.join()) break; }
    if(perm.join()===idx.join()) continue;
    tot++; const d=wordScore(W,idx)-wordScore(W,perm);
    hit+= d>0?1:(d===0?0.5:0); }
  return {hit,tot,acc:tot?hit/tot:0}; }
// Génesis 1 en hebreo consonántico (dominio público, de memoria).
const GENESIS = ('בראשית ברא אלהים את השמים ואת הארץ והארץ היתה תהו ובהו וחשך על פני תהום ורוח אלהים מרחפת על פני המים '+
 'ויאמר אלהים יהי אור ויהי אור וירא אלהים את האור כי טוב ויבדל אלהים בין האור ובין החשך ויקרא אלהים לאור יום ולחשך קרא לילה ויהי ערב ויהי בקר יום אחד '+
 'ויאמר אלהים יהי רקיע בתוך המים ויהי מבדיל בין מים למים ויעש אלהים את הרקיע ויבדל בין המים אשר מתחת לרקיע ובין המים אשר מעל לרקיע ויהי כן ויקרא אלהים לרקיע שמים ויהי ערב ויהי בקר יום שני '+
 'ויאמר אלהים יקוו המים מתחת השמים אל מקום אחד ותראה היבשה ויהי כן ויקרא אלהים ליבשה ארץ ולמקוה המים קרא ימים וירא אלהים כי טוב '+
 'ויאמר אלהים תדשא הארץ דשא עשב מזריע זרע עץ פרי עשה פרי למינו אשר זרעו בו על הארץ ויהי כן ותוצא הארץ דשא עשב מזריע זרע למינהו ועץ עשה פרי אשר זרעו בו למינהו וירא אלהים כי טוב ויהי ערב ויהי בקר יום שלישי '+
 'ויאמר אלהים יהי מארת ברקיע השמים להבדיל בין היום ובין הלילה והיו לאתת ולמועדים ולימים ושנים והיו למאורת ברקיע השמים להאיר על הארץ ויהי כן '+
 'ויעש אלהים את שני המארת הגדלים את המאור הגדל לממשלת היום ואת המאור הקטן לממשלת הלילה ואת הכוכבים ויתן אתם אלהים ברקיע השמים להאיר על הארץ ולמשל ביום ובלילה ולהבדיל בין האור ובין החשך וירא אלהים כי טוב ויהי ערב ויהי בקר יום רביעי '+
 'ויאמר אלהים ישרצו המים שרץ נפש חיה ועוף יעופף על הארץ על פני רקיע השמים ויברא אלהים את התנינים הגדלים ואת כל נפש החיה הרמשת אשר שרצו המים למיניהם ואת כל עוף כנף למינהו וירא אלהים כי טוב '+
 'ויברך אתם אלהים לאמר פרו ורבו ומלאו את המים בימים והעוף ירב בארץ ויהי ערב ויהי בקר יום חמישי '+
 'ויאמר אלהים תוצא הארץ נפש חיה למינה בהמה ורמש וחיתו ארץ למינה ויהי כן ויעש אלהים את חית הארץ למינה ואת הבהמה למינה ואת כל רמש האדמה למינהו וירא אלהים כי טוב '+
 'ויאמר אלהים נעשה אדם בצלמנו כדמותנו וירדו בדגת הים ובעוף השמים ובבהמה ובכל הארץ ובכל הרמש הרמש על הארץ ויברא אלהים את האדם בצלמו בצלם אלהים ברא אתו זכר ונקבה ברא אתם '+
 'ויברך אתם אלהים ויאמר להם אלהים פרו ורבו ומלאו את הארץ וכבשה ורדו בדגת הים ובעוף השמים ובכל חיה הרמשת על הארץ '+
 'ויאמר אלהים הנה נתתי לכם את כל עשב זרע זרע אשר על פני כל הארץ ואת כל העץ אשר בו פרי עץ זרע זרע לכם יהיה לאכלה ולכל חית הארץ ולכל עוף השמים ולכל רומש על הארץ אשר בו נפש חיה את כל ירק עשב לאכלה ויהי כן '+
 'וירא אלהים את כל אשר עשה והנה טוב מאד ויהי ערב ויהי בקר יום הששי').split(' ');
// Pesos de trigramas de letras: 22^3.
function newTri(){ return new Float32Array(24*24*24); } // 22 letras + inicio + fin
function padded(idx){ return [22,22,...idx,23,23]; }
function liveTri(T,w){ const idx=padded(normWord(w).map(c=>LETTERS.indexOf(c)));
  for(let k=0;k+2<idx.length;k++) T[(idx[k]*24+idx[k+1])*24+idx[k+2]]+=1; }
function triScore(T,idx0){ let s=0; const idx=padded(idx0);
  for(let k=0;k+2<idx.length;k++) s+=Math.log(1+T[(idx[k]*24+idx[k+1])*24+idx[k+2]]);
  return s; }
function shuffledTri(T){ const p=[...Array(22).keys()].map(i=>(i*7+3)%22); p.push(22,23);
  const U=newTri();
  for(let a=0;a<24;a++)for(let b=0;b<24;b++)for(let c=0;c<24;c++)
    U[(p[a]*24+p[b])*24+p[c]]=T[(a*24+b)*24+c];
  return U; }
function realVsShuffledTri(T,words){ let hit=0,tot=0;
  let seed=20261231; const rnd=()=>{ seed=(seed*1103515245+12345)%2147483648; return seed/2147483648; };
  for(const w of words){ const idx=normWord(w).map(c=>LETTERS.indexOf(c));
    if(idx.length<3) continue;
    let perm=[...idx];
    for(let tries=0;tries<10;tries++){ perm=[...idx];
      for(let i=perm.length-1;i>0;i--){ const j=Math.floor(rnd()*(i+1)); [perm[i],perm[j]]=[perm[j],perm[i]]; }
      if(perm.join()!==idx.join()) break; }
    if(perm.join()===idx.join()) continue;
    tot++; const d=triScore(T,idx)-triScore(T,perm);
    hit+= d>0?1:(d===0?0.5:0); }
  return {hit,tot,acc:tot?hit/tot:0}; }
function sealedEval(){
  const train=GENESIS, inTrain=new Set(train.map(w=>normWord(w).join('')));
  const sealed=CORPUS.filter(w=>!inTrain.has(normWord(w).join('')));
  const T=newTri(); train.forEach(w=>liveTri(T,w));
  const a=realVsShuffledTri(T,sealed), s=realVsShuffledTri(shuffledTri(T),sealed);
  const zero=realVsShuffledTri(newTri(),sealed);
  return {trainWords:train.length, sealedWords:sealed.length,
    aprendiz:a, revuelto:s, baseCero:zero, uniforme:0.5,
    bytes:24*24*24*4};
}
if (typeof module!=='undefined') module.exports={LETTERS,NAMES,VALUES,normWord,gematria,angle,point,chordLen,wordGeometry,CORPUS,GENESIS,newWeights,liveWord,predict,accuracy,maskedAccuracy,wordScore,realVsShuffled,newTri,liveTri,triScore,shuffledTri,realVsShuffledTri,shuffled,sealedEval};
// Séfer Yetzirá: 3 madres, 7 dobles, 12 simples; 231 puertas.
const MOTHERS=['א','מ','ש'], DOUBLES=['ב','ג','ד','כ','פ','ר','ת'];
const SIMPLES=LETTERS.filter(c=>!MOTHERS.includes(c)&&!DOUBLES.includes(c));
function letterClass(c){ return MOTHERS.includes(c)?'madre':(DOUBLES.includes(c)?'doble':'simple'); }
const GATES=22*21/2; // 231 pares de letras
// Raíz: tres primeras consonantes tras quitar prefijos frecuentes.
function rootOf(w){ let ls=normWord(w);
  while(ls.length>4 && 'והבלמשכ'.includes(ls[0])) ls=ls.slice(1);
  return ls.slice(0,3).join(''); }
function connections(w){
  const ls=normWord(w), g=gematria(w), root=rootOf(w);
  const sameRoot=CORPUS.filter(x=>normWord(x).join('')!==ls.join('')&&rootOf(x)===root);
  const shared=CORPUS.filter(x=>{ const xs=new Set(normWord(x));
    return normWord(x).join('')!==ls.join('')&&ls.filter(c=>xs.has(c)).length>=2; }).slice(0,8);
  const twins=CORPUS.filter(x=>normWord(x).join('')!==ls.join('')&&gematria(x)===g);
  const pairs=[]; for(let i=0;i<ls.length;i++)for(let j=i+1;j<ls.length;j++)pairs.push(ls[i]+ls[j]);
  return {root, sameRoot, shared, twins, pairs, gematria:g};
}
if (typeof module!=='undefined') Object.assign(module.exports,{MOTHERS,DOUBLES,SIMPLES,letterClass,GATES,rootOf,connections});
