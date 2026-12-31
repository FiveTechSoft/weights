// Soporte inglés/español: interfaz bilingüe, diccionario ES/EN
// a hebreo y transliteración por reglas declaradas. Sin red.
// En la página va tras core.js en el mismo script; en node
// requiere core.js. Nunca finge traducción: resolveWord dice
// si el hebreo vino de diccionario, transliteración o hebreo.
'use strict';
const _c = (typeof LETTERS !== 'undefined')
  ? { LETTERS, normWord }
  : require('./core.js');

// Diccionario incorporado (claves sin acentos ni mayúsculas).
const DICT_ES = {
  luz:'אור', paz:'שלום', sol:'חמה', luna:'לבנה', vida:'חיים',
  amor:'אהבה', tora:'תורה', principio:'בראשית', dios:'אלהים',
  sabado:'שבת', creacion:'יצירה', corazon:'לב', alma:'נפש',
  espiritu:'רוח', agua:'מים', fuego:'אש', tierra:'ארץ',
  cielo:'שמים', hombre:'אדם', mujer:'אשה', casa:'בית',
  ciudad:'עיר', rey:'מלך', pueblo:'עם', nombre:'שם',
  palabra:'דבר', verdad:'אמת', justicia:'צדק', sabiduria:'חכמה',
  bendicion:'ברכה', cancion:'שיר', jardin:'גן', arbol:'עץ',
  estrella:'כוכב', dia:'יום', noche:'לילה', pan:'לחם',
  vino:'יין', oro:'זהב', plata:'כסף', piedra:'אבן', mar:'ים',
  rio:'נהר', montana:'הר', desierto:'מדבר', hijo:'בן',
  hija:'בת', padre:'אב', madre:'אם', hermano:'אח',
  hermana:'אחות', bueno:'טוב', grande:'גדול', nuevo:'חדש',
  santo:'קדוש', gracia:'חסד', juicio:'משפט',
  conocimiento:'דעת', entendimiento:'בינה', oscuridad:'חושך',
  viento:'רוח', camino:'דרך', puerta:'שער', libro:'ספר',
  mano:'יד', ojo:'עין', boca:'פה', sangre:'דם', hueso:'עצם',
  flor:'פרח', semilla:'זרע', lluvia:'גשם', nieve:'שלג',
  nube:'ענן', sal:'מלח', miel:'דבש', leche:'חלב', salmo:'מזמור',
  oracion:'תפלה', pecado:'חטא', arrepentimiento:'תשובה'
};
const DICT_EN = {
  light:'אור', peace:'שלום', sun:'חמה', moon:'לבנה', life:'חיים',
  love:'אהבה', torah:'תורה', beginning:'בראשית', god:'אלהים',
  sabbath:'שבת', creation:'יצירה', heart:'לב', soul:'נפש',
  spirit:'רוח', water:'מים', fire:'אש', earth:'ארץ',
  heaven:'שמים', sky:'שמים', man:'אדם', woman:'אשה',
  house:'בית', city:'עיר', king:'מלך', people:'עם', name:'שם',
  word:'דבר', truth:'אמת', justice:'צדק', wisdom:'חכמה',
  blessing:'ברכה', song:'שיר', garden:'גן', tree:'עץ',
  star:'כוכב', day:'יום', night:'לילה', bread:'לחם',
  wine:'יין', gold:'זהב', silver:'כסף', stone:'אבן', sea:'ים',
  river:'נהר', mountain:'הר', desert:'מדבר', son:'בן',
  daughter:'בת', father:'אב', mother:'אם', brother:'אח',
  sister:'אחות', good:'טוב', great:'גדול', new:'חדש',
  holy:'קדוש', grace:'חסד', judgment:'משפט', knowledge:'דעת',
  understanding:'בינה', darkness:'חושך', wind:'רוח', way:'דרך',
  gate:'שער', book:'ספר', hand:'יד', eye:'עין', mouth:'פה',
  blood:'דם', bone:'עצם', flower:'פרח', seed:'זרע', rain:'גשם',
  snow:'שלג', cloud:'ענן', salt:'מלח', honey:'דבש', milk:'חלב',
  psalm:'מזמור', prayer:'תפלה', sin:'חטא', repentance:'תשובה'
};
const NAMES_EN = ['aleph','bet','gimel','dalet','he','vav','zayin',
  'het','tet','yod','kaf','lamed','mem','nun','samekh','ayin','pe',
  'tsadi','qof','resh','shin','tav'];
const CLASS_EN = { madre:'mother', doble:'double', simple:'simple' };

const STR = {
  es: {
    title:'Cábala de la Torá — el círculo de las 22 letras',
    gematria:'Guematría', geometry:'Geometría',
    perimeter:'perímetro de cuerdas', area:'área',
    unit:'círculo unidad', gatesWord:'puertas de la palabra',
    root:'Raíz aprox.', sameRoot:'misma raíz',
    shared:'Comparten letras', twins:'Gemelas de guematría',
    weights:'Pesos vivos', lived:'palabras vividas',
    scores:'esta palabra puntúa', vsShuffled:'revuelta',
    rewritten:'pesos reescritos en esta sesión',
    read:'Leer palabra', live:'Vivir palabra', spin:'Girar',
    pronounce:'🔊 Pronunciar',
    pronouncing:'Pronunciando con la voz hebrea del navegador…',
    pronounceNoVoice:'Tu navegador no ofrece voz hebrea: puede sonar con otra voz o no sonar.',
    pronounceUnsupported:'Este navegador no soporta pronunciación por voz.',
    stop:'Parar', placeholder:'luz · paz · חמה',
    aria:'Palabra en español, inglés o hebreo',
    originDict:'del diccionario', originTrans:'transliterado, no traducido',
    originHebrew:'hebreo directo', originFrom:'desde',
    mouse:'Ratón: arrastra el círculo para girarlo · clic en una letra para añadirla a la palabra · pasa por encima de una letra para ver sus conexiones.',
    note:'Séfer Yetzirá: <span class="madre">3 madres</span> (א מ ש), ' +
      '<span class="doble">7 dobles</span> (ב ג ד כ פ ר ת), ' +
      '<span class="simple">12 simples</span> · 231 puertas entre pares de letras. ' +
      'Escribe en español, inglés o hebreo: el diccionario incorporado traduce ' +
      'palabras conocidas y el resto se translitera por reglas declaradas, ' +
      'diciéndolo. Geometría, guematría y estadística de letras: no afirmamos ' +
      'lectura cabalística alguna. Los pesos de trigramas viven Génesis 1 y se ' +
      'reescriben al vivir palabras, sin entrenamiento costoso.'
  },
  en: {
    title:'Kabbalah of the Torah — the circle of the 22 letters',
    gematria:'Gematria', geometry:'Geometry',
    perimeter:'chord perimeter', area:'area',
    unit:'unit circle', gatesWord:'gates of the word',
    root:'Approx. root', sameRoot:'same root',
    shared:'Share letters', twins:'Gematria twins',
    weights:'Living weights', lived:'words lived',
    scores:'this word scores', vsShuffled:'shuffled',
    rewritten:'weights rewritten this session',
    read:'Read word', live:'Live word', spin:'Spin',
    pronounce:'🔊 Pronounce',
    pronouncing:'Pronouncing with the browser Hebrew voice…',
    pronounceNoVoice:'Your browser offers no Hebrew voice: it may sound with another voice or not at all.',
    pronounceUnsupported:'This browser does not support voice pronunciation.',
    stop:'Stop', placeholder:'light · peace · חמה',
    aria:'Word in English, Spanish or Hebrew',
    originDict:'from the dictionary',
    originTrans:'transliterated, not translated',
    originHebrew:'direct Hebrew', originFrom:'from',
    mouse:'Mouse: drag the circle to rotate it · click a letter to add it to the word · hover a letter to see its connections.',
    note:'Sefer Yetzirah: <span class="madre">3 mothers</span> (א מ ש), ' +
      '<span class="doble">7 doubles</span> (ב ג ד כ פ ר ת), ' +
      '<span class="simple">12 simples</span> · 231 gates between letter pairs. ' +
      'Type in English, Spanish or Hebrew: the built-in dictionary translates ' +
      'known words and the rest is transliterated by declared rules, ' +
      'saying so. Geometry, gematria and letter statistics: we claim no ' +
      'Kabbalistic reading. The trigram weights live Genesis 1 and are ' +
      'rewritten as words are lived, with no costly training.'
  }
};
const PRESET_LABELS = [
  ['חמה','sol','sun'], ['בראשית','principio','beginning'],
  ['אור','luz','light'], ['שלום','paz','peace'],
  ['תורה','torá','torah'], ['חיים','vida','life'],
  ['אהבה','amor','love'], ['יצירה','creación','creation'],
  ['אלהים','Dios','God'], ['שבת','sábado','sabbath']
];

// Forma vocalizada (niqqud) de palabras conocidas, para que
// la voz del navegador acierte las vocales. Claves en la
// forma normalizada del núcleo (finales םןףץך -> מנפצכ).
// Lo que no está aquí se pronuncia tal cual, sin inventar.
const VOCALIZED = {
  'חמה':'חַמָּה', 'בראשית':'בְּרֵאשִׁית', 'אור':'אוֹר',
  'שלומ':'שָׁלוֹם', 'תורה':'תּוֹרָה', 'חיימ':'חַיִּים',
  'אהבה':'אַהֲבָה', 'יצירה':'יְצִירָה', 'אלהימ':'אֱלֹהִים',
  'שבת':'שַׁבָּת', 'לבנה':'לְבָנָה', 'לב':'לֵב',
  'נפש':'נֶפֶשׁ', 'רוח':'רוּחַ', 'מימ':'מַיִם', 'אש':'אֵשׁ',
  'ארצ':'אֶרֶץ', 'שמימ':'שָׁמַיִם', 'אדמ':'אָדָם',
  'אשה':'אִשָּׁה', 'בית':'בַּיִת', 'עיר':'עִיר',
  'מלכ':'מֶלֶךְ', 'עמ':'עַם', 'שמ':'שֵׁם', 'דבר':'דָּבָר',
  'אמת':'אֱמֶת', 'צדק':'צֶדֶק', 'חכמה':'חָכְמָה',
  'ברכה':'בְּרָכָה', 'שיר':'שִׁיר', 'גנ':'גַּן', 'עצ':'עֵץ',
  'כוכב':'כּוֹכָב', 'יומ':'יוֹם', 'לילה':'לַיְלָה',
  'לחמ':'לֶחֶם', 'יינ':'יַיִן', 'זהב':'זָהָב',
  'כספ':'כֶּסֶף', 'אבנ':'אֶבֶן', 'ימ':'יָם', 'נהר':'נָהָר',
  'הר':'הַר', 'מדבר':'מִדְבָּר', 'בנ':'בֵּן', 'בת':'בַּת',
  'אב':'אָב', 'אמ':'אֵם', 'אח':'אָח', 'אחות':'אָחוֹת',
  'טוב':'טוֹב', 'גדול':'גָּדוֹל', 'חדש':'חָדָשׁ',
  'קדוש':'קָדוֹשׁ', 'חסד':'חֶסֶד', 'משפט':'מִשְׁפָּט',
  'דעת':'דַּעַת', 'בינה':'בִּינָה', 'חושכ':'חוֹשֶׁךְ',
  'דרכ':'דֶּרֶךְ', 'שער':'שַׁעַר', 'ספר':'סֵפֶר',
  'יד':'יָד', 'עינ':'עַיִן', 'פה':'פֶּה', 'דמ':'דָּם',
  'עצמ':'עֶצֶם', 'פרח':'פֶּרַח', 'זרע':'זֶרַע',
  'גשמ':'גֶּשֶׁם', 'שלג':'שֶׁלֶג', 'עננ':'עָנָן',
  'מלח':'מֶלַח', 'דבש':'דְּבַשׁ', 'חלב':'חָלָב',
  'מזמור':'מִזְמוֹר', 'תפלה':'תְּפִלָּה', 'חטא':'חֵטְא',
  'תשובה':'תְּשׁוּבָה'
};
function pronounceText(word){
  const key = _c.normWord(word).join('');
  return VOCALIZED[key] || key;
}
function normKey(w){
  return String(w).toLowerCase()
    .replace(/ñ/g, '\u0001')
    .normalize('NFD').replace(/[\u0300-\u036f]/g, '')
    .replace(/\u0001/g, 'ñ')
    .replace(/[^a-zñ ]/g, ' ').replace(/\s+/g, ' ').trim();
}
// Transliteración declarada: dígrafos antes que letras sueltas.
// j: español→ח, inglés→י. ch→ח en ambos (como en nombres
// hebreos). Vocales: a→א e→ה i→י o→ו u→ו.
function transliterate(w, lang){
  const s = normKey(w).replace(/ /g, '');
  const digraphs = [['sh','ש'],['kh','ח'],['ch','ח'],['ts','צ'],
    ['tz','צ'],['ph','פ'],['th','ת'],['qu','ק'],['ll','י']];
  const single = { a:'א', b:'ב', d:'ד', e:'ה', f:'פ', g:'ג',
    h:'ה', i:'י', k:'כ', l:'ל', m:'מ', n:'נ', 'ñ':'נ', o:'ו',
    p:'פ', q:'ק', r:'ר', s:'ס', t:'ת', u:'ו', v:'ב', w:'ו',
    x:'קס', y:'י', z:'ז', j:(lang === 'es' ? 'ח' : 'י') };
  let out = '', i = 0;
  while (i < s.length){
    const two = s.slice(i, i + 2);
    const dg = digraphs.find(d => d[0] === two);
    if (dg){ out += dg[1]; i += 2; continue; }
    const ch = s[i];
    if (ch === 'c'){
      const next = s[i + 1] || '';
      out += ('ei'.includes(next) ? 'ס' : 'ק'); i++; continue;
    }
    if (single[ch]) out += single[ch];
    i++;
  }
  return _c.normWord(out).join('');
}
// Resuelve entrada ES/EN/hebreo. Devuelve {hebrew, source,
// fromLang, input}: source = dictionary|transliteration|hebrew.
function resolveWord(input, lang){
  const raw = String(input || '').trim();
  const hebrewLetters = _c.normWord(raw);
  const hasLatin = /[a-zA-ZñÑáéíóúÁÉÍÓÚüÜ]/.test(raw);
  if (hebrewLetters.length && !hasLatin)
    return { hebrew: hebrewLetters.join(''), source:'hebrew',
             fromLang:'he', input: raw };
  const key = normKey(raw);
  if (!key) return { hebrew:'', source:'empty', fromLang:lang, input: raw };
  const order = lang === 'en' ? ['en','es'] : ['es','en'];
  const dicts = { es: DICT_ES, en: DICT_EN };
  // frase: cada palabra del diccionario si todas están
  const tokens = key.split(' ');
  for (const L of order){
    if (tokens.every(t => dicts[L][t]))
      return { hebrew: tokens.map(t => dicts[L][t]).join(''),
               source:'dictionary', fromLang:L, input: raw };
  }
  return { hebrew: transliterate(raw, lang),
           source:'transliteration', fromLang:lang, input: raw };
}
if (typeof module !== 'undefined')
  module.exports = { DICT_ES, DICT_EN, NAMES_EN, CLASS_EN, STR,
                     PRESET_LABELS, VOCALIZED, pronounceText,
                     normKey, transliterate, resolveWord };
