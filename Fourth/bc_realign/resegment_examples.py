"""Original streaming ASR examples. Removing ｜ restores each source block verbatim."""

EXAMPLES = {
    "zh": (
        "我查了记录，｜3月15号那天｜下午两点半，｜西站北门｜就已经关了。",
        "先别点那个——｜等我一下，｜先把 Wi-Fi 关掉，｜再扫一遍｜屏幕上的二维码。",
    ),
    "en": (
        "Dr. Reyes said,｜ “Keep the receipt.”｜ We paid $18.50｜ for two tickets｜ on June 3rd.",
        "I sent the PDF—｜ no, sorry,｜ I only saved it｜ as a draft.",
    ),
    "ko": (
        "다음 주 금요일｜ 오후 두 시에｜ 서울역 앞에서｜ 만나기로 했는데｜ 시간 괜찮으세요?",
        "아까 보낸 건｜ 최종본이…｜ 아, 잠깐만요.｜ 파일 이름에｜ ‘수정 전’이라고｜ 적혀 있네요.",
    ),
    "ja": (
        "来週の水曜日、｜午後三時半に｜品川駅の改札で｜待ち合わせませんか？",
        "さっきのメール、｜件名に「至急」って｜書いてあったけど、｜添付のPDFファイルが｜開けないんです。",
    ),
    "ru": (
        "В пятницу утром｜ я заехал на почту,｜ а там записка:｜ «До 15 мая｜ мы на ремонте».",
        "У нас пропал Wi-Fi…｜ Хотя постой,｜ на моём телефоне｜ всё работает.",
    ),
    "es": (
        "El 3 de abril｜ salimos de Málaga｜ a las 6:20｜ y aun así｜ perdimos el enlace.",
        "Perdona, ¿has dicho｜ «quince» o «cincuenta»?｜ Con tanto ruido｜ apenas te oigo.",
    ),
    "pt": (
        "Na terça passada,｜ peguei o ônibus｜ das 7h30｜ e cheguei ao trabalho｜ antes das oito.",
        "Eu ia pagar｜ com o cartão…｜ Quer dizer,｜ dá pra fazer｜ um Pix agora?",
    ),
    "it": (
        "Il 12 maggio｜ ho preso il treno｜ delle 8:15｜ per Bologna,｜ ma a metà strada｜ ci hanno fatto scendere.",
        "Sul display c’è scritto｜ «PIN errato».｜ Aspetta un attimo…｜ ho usato il codice｜ dell’altra carta!",
    ),
    "de": (
        "Ab nächstem Montag｜ fährt der ICE｜ nach Hamburg｜ schon um 6:15 Uhr｜ von Gleis sieben.",
        "Auf dem Schild steht｜ „Eingang um die Ecke“,｜ aber da hinten｜ ist alles abgesperrt.",
    ),
    "fr": (
        "Le 14 juillet,｜ on s’est retrouvés｜ devant la gare｜ à 8 h 30｜ pour voir le défilé.",
        "L’écran affiche｜ « Accès refusé ».｜ Tu as bien saisi｜ le code reçu｜ par SMS ?",
    ),
    "ar": (
        "وصلنا إلى المطار｜ في السابعة والنصف،｜ لكن الرحلة تأخرت｜ أكثر من ساعتين.",
        "هل وصلتك رسالة｜ فيها رمز التحقق؟｜ أرسلتها مرتين،｜ آخر مرة｜ الساعة ٩:١٥.",
    ),
    "th": (
        "พรุ่งนี้ตอนเช้า｜เรานัดกัน｜ที่สถานีสยาม｜ตอนแปดโมงครึ่ง｜ใช่ไหมครับ",
        "เมื่อกี้บอกว่า｜วันที่ 15｜หรือวันที่ 25 คะ｜ พอดีสายหลุด｜เลยได้ยินไม่ชัด",
    ),
}

# Each pair is a separate source block, even when adjacent languages match.
MIXED = [
    (
        ("zh", "你到哪儿了？｜我在北门｜等了十分钟了。"),
        ("ko", "북문이요?｜ 저는 남문 앞에｜ 서 있는데요."),
        ("zh", "那你别动，｜我过去找你。"),
    ),
    (
        ("en", "How much luggage｜ can I take｜ on this flight?"),
        ("ru", "В салон можно взять｜ одну сумку｜ до 8 кг."),
        ("en", "One carry-on,｜ up to 8 kg."),
    ),
    (
        ("ar", "هل تشمل الغرفة｜ وجبة الإفطار؟"),
        ("th", "รวมอาหารเช้าค่ะ｜ ห้องอาหาร｜อยู่ชั้นสอง｜เปิดตอนหกโมงเช้า"),
        ("ar", "شكرًا جزيلًا."),
    ),
    (
        ("es", "¿Cómo se dice｜ «ida y vuelta»｜ en francés?"),
        ("fr", "Un aller-retour."),
        ("fr", "Un aller-retour｜ pour Lyon,｜ s’il vous plaît."),
    ),
    (
        ("ja", "ここを押すと、｜こんな音声が｜流れるんです。"),
        ("en", "Please insert your card｜ and enter your PIN."),
        ("ja", "暗証番号は｜ここで入力ですね。"),
    ),
    (
        ("pt", "Você chegou a testar｜ a versão 3.2.1｜ antes de sair?"),
        ("it", "Sì, ma sul telefono｜ di mia sorella｜ si blocca appena—"),
        ("de", "Moment,｜ genau denselben Fehler｜ hatte ich gestern｜ nach dem Update."),
        ("it", "Dopo l’aggiornamento?｜ Allora riprovo subito."),
    ),
    (
        ("zh", "我说的是首尔时间｜周四下午三点，｜你刚才说的"),
        ("ko", "아니요,｜ 목요일이 아니라｜ 금요일이요.｜ 초대장에는｜ 오후 3시 30분으로｜ 적혀 있어요."),
        ("en", "Sorry, I meant｜ Friday at 3:30,｜ Seoul time."),
        ("en", "Friday?｜ I’m on a train｜ until four."),
        ("zh", "那改到四点半，｜还是原来的链接，｜不用重新发。"),
    ),
]
