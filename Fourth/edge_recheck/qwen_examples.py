"""Synthetic one-window demonstrations for text-only verification of spoken numbers."""

from __future__ import annotations

RULES: dict[str, str] = {
    "zh": (
        "中文分清逐位读码、数量和概数。编号里的幺可读作一，前导零不能丢。"
        "“这一点”“正方形”不要硬拆成数字或正号。分清百分比和百分点、增加到和增加了。"
        "年号简称、含糊的省位读法接近窗口边缘时不能擅自补位。"
    ),
    "en": (
        "英语区分年份、时刻和编号。编号中的 oh 可表示零。保留序数、AM/PM、"
        "否定、数量级和币种。勿将相邻报数随意拼成一个数，也勿仅据同音改型号。"
    ),
    "ko": (
        "韩语按量词区分固有数词与汉字数词。分清 시 和 시간、만 和 억。"
        "A분의 B 是 B/A。检查助词所连的单位和否定，单个 이、일 不一定是数词。"
    ),
    "ja": (
        "日语结合助数词判断和语与汉语数词读法。A分のB 是 B/A。区分時和時間、"
        "日和日間、万和億。保留否定和型号，不能把读音相似的词都当数词。"
    ),
    "it": "意大利语注意连写数词、省音和 virgola 小数。保留 mila、milioni、币种与否定。",
    "ru": "俄语结合数词和量词的格变化判断，核对基数与序数、тысяч 和 миллионов 的量级与否定。",
    "fr": "法语按完整复合数词判断，区分 quatre-vingt-dix 与 quatre-vingts。注意 virgule 和 pour cent。",
    "pt": "葡萄牙语注意数词阴阳性、连接词 e 与 vírgula 小数。检查 mil 和 milhão 的量级与否定。",
    "de": "德语注意个位在前的复合数词、Komma 小数、Uhr 时刻。保留单位和否定。",
    "es": "西班牙语注意连写数词、连接词 y 与 coma 小数。区分 mil、millón 和百分比，核对否定。",
    "ar": "阿拉伯语可混用 ٠١٢٣ 和 0123。按完整数词核对个位与十位、性和格、千与百万及百分号。",
}

# Each pair quotes literal evidence from the reference and recognition, in order.
# All examples are for a head window. Only the outer start can be marked missing.
EXAMPLES: dict[str, list[tuple[str, str, str, list[list[str]]]]] = {
    "zh": [
        ("编号是0716。", "编号是零七幺六。", "itn", [["0716", "零七幺六"]]),
        ("约有40到50人。", "约有四五十人。", "itn", [["40到50人", "四五十人"]]),
        (
            "每箱1.5公斤，共12箱。",
            "每箱一点五公斤，共十二箱。",
            "itn",
            [["1.5公斤", "一点五公斤"], ["12箱", "十二箱"]],
        ),
        ("2022年搬来这里。", "二二年搬来这里。", "uncertain", []),
        ("今天不发这批货。", "今天发这批货。", "conflict", []),
        ("我们一直在讨论的这个方案。", "我们一直在讨论这个方案。", "minor", []),
        ("门牌号是302。", "门牌号是三零二七。", "conflict", []),
        ("上周五我们签了合同。", "我们签了合同。", "missing", []),
    ],
    "en": [
        (
            "Meet at 6:45 PM tomorrow.",
            "Meet at six forty-five p.m. tomorrow.",
            "itn",
            [["6:45 PM", "six forty-five p.m."]],
        ),
        (
            "Room 304 is free.",
            "Room three oh four is free.",
            "itn",
            [["304", "three oh four"]],
        ),
        (
            "It cost $2,500.",
            "It cost twenty-five hundred dollars.",
            "itn",
            [["$2,500", "twenty-five hundred dollars"]],
        ),
        ("May 3rd works.", "May third works.", "itn", [["3rd", "third"]]),
        ("Use the T9 adapter.", "Use the D9 adapter.", "conflict", []),
        ("The code is 007.", "The code is seven.", "conflict", []),
        ("I checked the list.", "i checked the list", "same", []),
        ("Before lunch we moved the boxes.", "We moved the boxes.", "missing", []),
    ],
    "ko": [
        ("전체의 3/4입니다.", "전체의 사분의 삼입니다.", "itn", [["3/4", "사분의 삼"]]),
        (
            "오후 2시 반에 만나요.",
            "오후 두 시 반에 만나요.",
            "itn",
            [["2시 반", "두 시 반"]],
        ),
        (
            "예산은 5천만 원입니다.",
            "예산은 오천만 원입니다.",
            "itn",
            [["5천만 원", "오천만 원"]],
        ),
        (
            "손님이 21명 왔어요.",
            "손님이 스물한 명 왔어요.",
            "itn",
            [["21명", "스물한 명"]],
        ),
        ("3배로 늘었어요.", "세 배로 늘었어요.", "itn", [["3배", "세 배"]]),
        ("총 8천만 원입니다.", "총 팔억 원입니다.", "conflict", []),
        ("이건 안 돼요.", "이건 돼요.", "conflict", []),
        ("지난달에 새 사무실로 옮겼어요.", "새 사무실로 옮겼어요.", "missing", []),
    ],
    "ja": [
        ("残りは2/5です。", "残りは五分の二です。", "itn", [["2/5", "五分の二"]]),
        ("午後4時半に出ます。", "午後四時半に出ます。", "itn", [["4時半", "四時半"]]),
        (
            "りんごを3つ買いました。",
            "りんごをみっつ買いました。",
            "itn",
            [["3つ", "みっつ"]],
        ),
        (
            "合計で2万5000円です。",
            "合計で二万五千円です。",
            "itn",
            [["2万5000円", "二万五千円"]],
        ),
        (
            "料金は5%上がりました。",
            "料金は五パーセント上がりました。",
            "itn",
            [["5%", "五パーセント"]],
        ),
        ("所要時間は15分です。", "所要時間は五十分です。", "conflict", []),
        ("受付は終わっていません。", "受付は終わっています。", "conflict", []),
        ("2021年に発売しました。", "二十一年に発売しました。", "uncertain", []),
    ],
    "it": [
        ("Ho 38 anni.", "Ho trentotto anni.", "itn", [["38 anni", "trentotto anni"]]),
        (
            "Costa 2,5 euro.",
            "Costa due virgola cinque euro.",
            "itn",
            [["2,5 euro", "due virgola cinque euro"]],
        ),
        ("Servono 2 milioni.", "Servono duemila.", "conflict", []),
    ],
    "ru": [
        ("Я ждал 3 часа.", "Я ждал три часа.", "itn", [["3 часа", "три часа"]]),
        (
            "Это 25%.",
            "Это двадцать пять процентов.",
            "itn",
            [["25%", "двадцать пять процентов"]],
        ),
        ("Нам нужно 16 мест.", "Нам нужно шестьдесят мест.", "conflict", []),
    ],
    "fr": [
        (
            "Il reste 92 places.",
            "Il reste quatre-vingt-douze places.",
            "itn",
            [["92 places", "quatre-vingt-douze places"]],
        ),
        (
            "La hausse est de 7 %.",
            "La hausse est de sept pour cent.",
            "itn",
            [["7 %", "sept pour cent"]],
        ),
        ("Il reste 80 euros.", "Il reste quatre-vingt-dix euros.", "conflict", []),
    ],
    "pt": [
        (
            "Chegaram 22 caixas.",
            "Chegaram vinte e duas caixas.",
            "itn",
            [["22 caixas", "vinte e duas caixas"]],
        ),
        (
            "São 1,5 litros.",
            "São um vírgula cinco litros.",
            "itn",
            [["1,5 litros", "um vírgula cinco litros"]],
        ),
        ("Faltam 15 dias.", "Faltam cinquenta dias.", "conflict", []),
    ],
    "de": [
        (
            "Wir haben 64 Plätze.",
            "Wir haben vierundsechzig Plätze.",
            "itn",
            [["64 Plätze", "vierundsechzig Plätze"]],
        ),
        (
            "Es sind 3,5 Meter.",
            "Es sind drei Komma fünf Meter.",
            "itn",
            [["3,5 Meter", "drei Komma fünf Meter"]],
        ),
        ("Das kostet 46 Euro.", "Das kostet vierundsechzig Euro.", "conflict", []),
    ],
    "es": [
        (
            "Quedan 31 días.",
            "Quedan treinta y un días.",
            "itn",
            [["31 días", "treinta y un días"]],
        ),
        (
            "Pesa 2,5 kilos.",
            "Pesa dos coma cinco kilos.",
            "itn",
            [["2,5 kilos", "dos coma cinco kilos"]],
        ),
        ("El máximo es 12%.", "El máximo es veinte por ciento.", "conflict", []),
    ],
    "ar": [
        (
            "بقي ٢٣ يومًا.",
            "بقي ثلاثة وعشرون يومًا.",
            "itn",
            [["٢٣ يومًا", "ثلاثة وعشرون يومًا"]],
        ),
        (
            "الخصم 15٪.",
            "الخصم خمسة عشر في المئة.",
            "itn",
            [["15٪", "خمسة عشر في المئة"]],
        ),
        ("السعر ٥٠ دينارًا.", "السعر خمسة عشر دينارًا.", "conflict", []),
    ],
}
