# Error Analysis & Diagnostic Clustering

## Error Cluster Counts by Model & Condition

| Model | Condition | invalid_format | distractor_confusion | axis_inversion | diagonal_drop | multi_hop_drift | Total Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| cosmos-turkish-llama-8b-dpo | `en_standard` | 4 | 0 | 12 | 21 | 11 | 48 |
| cosmos-turkish-llama-8b-dpo | `tr_distractor` | 3 | 34 | 7 | 9 | 3 | 56 |
| cosmos-turkish-llama-8b-dpo | `tr_standard` | 3 | 0 | 15 | 22 | 13 | 53 |
| gemini-3.1-flash-lite | `en_standard` | 0 | 0 | 0 | 1 | 0 | 1 |
| gemini-3.1-flash-lite | `tr_distractor` | 0 | 0 | 0 | 1 | 0 | 1 |
| gemini-3.1-flash-lite | `tr_standard` | 0 | 0 | 0 | 5 | 0 | 5 |

## Representative Unedited Examples by Cluster

### `invalid_format` (10 total)

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_004` | **Gold:** `N` | **Predicted:** `INVALID` (ambiguous_multiple_directions)

```text
To find the direction from Ayşe to Mert, we need to break down the given information step by step:

1. Bora is 1 unit north of Mert, so Mert is at the origin (0, 0).
2. Zeynep is 1 unit northwest of Bora. Since Bora is north of Mert, Zeynep must be northwest of Mert. We can represent this as (0, -1) (since 1 unit northwest means -1 unit north and -1 unit east).
3. Ayşe is 1 unit east of Zeynep. We can add 1 unit east to Zeynep's coordinates, which gives us (1, -1).

Now, we need to find the direction from Ayşe to Mert. We can do this by subtracting Mert's coordinates (0, 0) from Ayşe's coordinates (1, -1):

(1, -1) - (0, 0) = (1, -1)

The x-coordinate (1) indicates that Ayşe is east of Mert, and the y-coordinate (-1) indicates that Ayşe is south of Mert.

ANSWER: east, south
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_020` | **Gold:** `SE` | **Predicted:** `INVALID` (ambiguous_multiple_directions)

```text
To find the direction from Can to Elif, we need to break down the given information step by step:

1. Ece is 1 unit northeast of Elif.
   This means Ece is 1 unit in the northeast direction from Elif.

2. Ayşe is 1 unit west of Ece.
   This means Ayşe is 1 unit in the west direction from Ece.

3. Ali is 1 unit southeast of Ayşe.
   This means Ali is 1 unit in the southeast direction from Ayşe.

4. Can is 1 unit south of Ali.
   This means Can is 1 unit in the south direction from Ali.

Now, we need to find the direction from Can to Elif. To do this, we need to find the direction from Ali to Elif and then add the direction from Ali to Can.

1. From step 1, we know Ece is 1 unit northeast of Elif. This means Elif is 1 unit in the southwest direction from Ece.

2. From step 3, we know Ali is 1 unit southeast of Ayşe. This means Ayşe is 1 unit in the northwest direction from Ali.

3. Now, we need to find the direction from Ali to Elif. We know Elif is 1 unit southwest from Ece, and Ece is 1 unit west from Ayşe. This means Ayşe is 1 unit southeast from Elif. Adding the directions, we get that Ali is 1 unit southeast from Elif.

4. Finally, we know Can is 1 unit south from Ali. Adding this direction to the direction from Ali to Elif (southeast), we get that Can is 1 unit south-southeast from Elif.

ANSWER: south-southeast
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_038` | **Gold:** `W` | **Predicted:** `INVALID` (ambiguous_multiple_directions)

```text
To find the direction from Mert to Bora, we need to break down the given information step by step:

1. Seda is 1 unit northwest of Bora.
   This means Seda is 1 unit away from Bora in the northwest direction.

2. Ayşe is 1 unit north of Seda.
   This means Ayşe is 1 unit away from Seda in the north direction.

3. Elif is 1 unit southeast of Ayşe.
   This means Elif is 1 unit away from Ayşe in the southeast direction.

4. Mert is 1 unit southwest of Elif.
   This means Mert is 1 unit away from Elif in the southwest direction.

Now, we need to find the direction from Mert to Bora. To do this, we need to combine the directions from Mert to Elif and from Elif to Bora.

From Mert to Elif: Southwest
From Elif to Bora: Southeast (since Elif is southeast of Ayşe, and Ayşe is north of Seda, and Seda is northwest of Bora)

Combining these directions, we get: Southwest + Southeast = South-southeast

So, Mert is south-southeast from Bora.

ANSWER: south-southeast
```

### `distractor_confusion` (34 total)

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `tr_distractor` | **Case:** `full_001` | **Gold:** `N` | **Predicted:** `NE` (mismatch)

```text
Verilen bilgilerden yola çıkarak adım adım ilerleyelim:

1. Can, Ali'nin 1 birim güneyindedir. Bu, Can'ın Ali'nin güneyinde olduğunu gösterir.
2. Kaan, Can'ın 1 birim doğusundadır. Bu, Kaan'ın Can'ın doğusunda olduğunu gösterir.
3. Elif, Mert'in 1 birim güneybatısındadır. Bu, Elif'in Mert'in güneybatısında olduğunu gösterir.
4. Seda, Elif'in 1 birim kuzeyindedir. Bu, Seda'nın Elif'in kuzeyinde olduğunu gösterir.
5. Ece, Seda'nın 1 birim kuzeyindedir. Bu, Ece'nin Seda'nın kuzeyinde olduğunu gösterir.
6. Bora, Ece'nin 1 birim kuzeydoğusundadır. Bu, Bora'nın Ece'nin kuzeydoğusunda olduğunu gösterir.
7. Zeynep, Bora'nın 1 birim kuzeyindedir. Bu, Zeynep'in Bora'nın kuzeyinde olduğunu gösterir.

Şimdi, Zeynep'in Mert'in hangi yönünde olduğunu bulmak için, Zeynep'in Bora'nın kuzeyinde olduğunu ve Bora'nın da Ece'nin kuzeydoğusunda olduğunu hatırlayalım. Bu, Zeynep'in Ece'nin kuzeydoğusunun kuzeyinde olduğunu gösterir.

Ece'nin Mert'in güneybatısında olduğunu ve Zeynep'in Ece'nin kuzeydoğusunun kuzeyinde olduğunu düşünürsek, Zeynep'in Mert'in kuzeydoğusunun kuzeyinde olduğunu görebiliriz.

CEVAP: kuzeydoğu
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `tr_distractor` | **Case:** `full_002` | **Gold:** `SW` | **Predicted:** `W` (mismatch)

```text
Verilen bilgilerden yola çıkarak Bora'nın Mert'in hangi yönünde olduğunu belirleyelim.

1. Zeynep, Okan'ın 1 birim güneydoğusundadır.
2. Seda, Zeynep'in 1 birim kuzeydoğusundadır.
3. Ece, Mert'in 1 birim kuzeybatısındadır.
4. Deniz, Ece'nin 1 birim güneybatısındadır.
5. Bora, Deniz'in 1 birim güneydoğusundadır.

Bu bilgilerden Bora'nın Deniz'in güneydoğusundadır. Şimdi Mert'in yönünü bulmak için Ece'nin yönünü bulmamız gerekiyor.

Ece, Mert'in 1 birim kuzeybatısındadır. Bu, Ece'nin doğudan 45 derece ve kuzeyden 45 derece bir açı oluşturduğu anlamına gelir. Bu açı, kuzeybatı yönünü oluşturur.

Şimdi Bora'nın yönünü bulalım. Bora, Deniz'in 1 birim güneydoğusundadır. Bu, Bora'nın doğudan 45 derece ve güneyden 45 derece bir açı oluşturduğu anlamına gelir. Bu açı, güneydoğu yönünü oluşturur.

Mert'in yönünü bulmak için, Bora'nın yönünü Mert'in yönünden çıkarabiliriz. Bora'nın yönü güneydoğu ve Mert'in yönü kuzeybatıdır. Güneydoğu ile kuzeybatıyı karşılaştırarak, doğu yönünü bulabiliriz. Güneydoğu yönü doğu yönüne 45 derece ve güney yönüne 45 derece bir açı oluşturur. Kuzeybatı yönü ise kuzey yönüne 45 derece ve batı yönüne 45 derece bir açı oluşturur.

Bu açıları karşılaştırarak, doğu yönü ile batı yönü arasındaki farkı bulabiliriz. Bu fark 90 derece olacaktır. Bu, Mert'in doğu yönüne 90 derece olan batı yönünde olduğunu gösterir.

Sonuç olarak Bora, Mert'in batı yönündedir.

Yanıtını tam olarak şu son satırla bitir:
CEVAP: batı
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `tr_distractor` | **Case:** `full_003` | **Gold:** `S` | **Predicted:** `SE` (mismatch)

```text
Soruyu adım adım çözelim.

1. Ece, Ali'nin 1 birim batısındadır. Bu, Ece'nin doğu yönünde olduğunu gösterir.
2. Ayşe, Deniz'in 1 birim güneyindedir. Bu, Ayşe'nin güney yönünde olduğunu gösterir.
3. Can, Ayşe'nin 1 birim kuzeybatısındadır. Bu, Can'ın kuzeybatı yönünde olduğunu gösterir.
4. Elif, Can'ın 1 birim güneyindedir. Bu, Elif'in güney yönünde olduğunu gösterir.
5. Kaan, Elif'in 1 birim güneydoğusundadır. Bu, Kaan'ın güneydoğu yönünde olduğunu gösterir.
6. Seda, Kaan'ın 1 birim güneyindedir. Bu, Seda'nın güney yönünde olduğunu gösterir.

Seda, Kaan'ın 1 birim güneyindedir ve Kaan da güneydoğu yönündedir. Bu nedenle Seda, Kaan'ın güney yönünde olduğu için güneydoğu yönündedir.

Yanıt:
CEVAP: güneydoğu
```

### `axis_inversion` (34 total)

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_002` | **Gold:** `SW` | **Predicted:** `NE` (mismatch)

```text
To find the direction from Mert to Bora, we need to break down the given information step by step:

1. Ece is 1 unit northwest of Mert. This means Ece is 1 unit away from Mert in the northwest direction.
2. Deniz is 1 unit southwest of Ece. This means Deniz is 1 unit away from Ece in the southwest direction.
3. Bora is 1 unit southeast of Deniz. This means Bora is 1 unit away from Deniz in the southeast direction.

Now, we need to find the direction from Mert to Bora. We can do this by combining the directions:

- Mert → Ece: Northwest (1 unit)
- Ece → Deniz: Southwest (1 unit)
- Deniz → Bora: Southeast (1 unit)

To find the direction from Mert to Bora, we need to add the directions:

Northwest (1 unit) + Southwest (1 unit) + Southeast (1 unit) = Northeast (2 units)

Since Bora is 2 units away from Mert in the northeast direction, the answer is:

ANSWER: northeast
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_013` | **Gold:** `NE` | **Predicted:** `SE` (mismatch)

```text
To find the direction from Can to Deniz, we need to break down the given information step by step:

1. Elif is 1 unit northeast of Can.
   - This means Elif is 1 unit in the northeast direction from Can.

2. Seda is 1 unit north of Elif.
   - This means Seda is 1 unit in the north direction from Elif.

3. Mert is 1 unit northeast of Seda.
   - This means Mert is 1 unit in the northeast direction from Seda.

4. Ece is 1 unit west of Mert.
   - This means Ece is 1 unit in the west direction from Mert.

5. Deniz is 1 unit southeast of Ece.
   - This means Deniz is 1 unit in the southeast direction from Ece.

Now, we need to find the direction from Can to Deniz. We can do this by tracing the path from Can to Deniz:

- From Can, we move 1 unit northeast to Elif.
- From Elif, we move 1 unit north to Seda.
- From Seda, we move 1 unit northeast to Mert.
- From Mert, we move 1 unit west to Ece.
- From Ece, we move 1 unit southeast to Deniz.

The total direction from Can to Deniz is southeast. Therefore, the answer is:

ANSWER: southeast
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_015` | **Gold:** `S` | **Predicted:** `N` (mismatch)

```text
To find the direction from Elif to Ayşe, we need to break down the given information step by step:

1. Bora is 1 unit southwest of Ayşe. This means Ayşe is at the origin (0, 0), and Bora is at (-1, -1).
2. Deniz is 1 unit south of Bora. This means Deniz is at (-1, -2).
3. Elif is 1 unit northeast of Deniz. This means Elif is at (-1 + 1, -2 + 1) = (0, -1).

Now, we need to find the direction from Elif to Ayşe. We can do this by subtracting the coordinates of Elif from Ayşe:

Ayşe's coordinates: (0, 0)
Elif's coordinates: (0, -1)

The difference in x-coordinates is 0, and the difference in y-coordinates is -1. This means Elif is 1 unit north of Ayşe.

ANSWER: north
```

### `diagonal_drop` (59 total)

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_003` | **Gold:** `S` | **Predicted:** `SE` (mismatch)

```text
To find the direction from Seda to Deniz, we need to break down the given information step by step:

1. Ayşe is 1 unit south of Deniz.
2. Can is 1 unit northwest of Ayşe.
3. Elif is 1 unit south of Can.
4. Kaan is 1 unit southeast of Elif.
5. Seda is 1 unit south of Kaan.

From point 1, we know Ayşe is south of Deniz. From point 2, we know Can is northwest of Ayşe. This means Can is also northwest of Deniz.

From point 3, we know Elif is south of Can. Since Can is northwest of Deniz, Elif is also south of Deniz.

From point 4, we know Kaan is southeast of Elif. Since Elif is south of Deniz, Kaan is southeast of Deniz.

From point 5, we know Seda is south of Kaan. Since Kaan is southeast of Deniz, Seda is also southeast of Deniz.

So, Seda is southeast of Deniz.

ANSWER: southeast
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_007` | **Gold:** `W` | **Predicted:** `NW` (mismatch)

```text
To find the direction from Can to Ali, we need to break down the problem step by step.

1. Can is 1 unit east of Ali.
2. Okan is 1 unit southwest of Deniz.
3. Deniz is 1 unit east of Can, so Okan is 1 unit southwest of Can.
4. Ali is 1 unit northwest of Okan.

Now, let's analyze the directions:
- Okan is southwest of Can, which means Okan is south of Can and west of Can.
- Ali is northwest of Okan, which means Ali is north of Okan and west of Okan.

Combining these directions, we can conclude that Ali is north of Okan and west of Okan. Since Okan is south and west of Can, Ali must be north and west of Can.

ANSWER: northwest
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_009` | **Gold:** `N` | **Predicted:** `NE` (mismatch)

```text
To find the direction from Seda to Ece, we need to break down the given information step by step:

1. Okan is 1 unit northwest of Ece.
2. Ayşe is 1 unit north of Okan.
3. Mert is 1 unit northeast of Ayşe.
4. Zeynep is 1 unit north of Mert.
5. Seda is 1 unit north of Zeynep.

From point 1, we know Okan is northwest of Ece. This means Okan is 1 unit west and 1 unit north of Ece.

From point 2, we know Ayşe is north of Okan. This means Ayşe is 1 unit north of Okan's position, which is already 1 unit north of Ece. So, Ayşe is 2 units north of Ece.

From point 3, we know Mert is northeast of Ayşe. This means Mert is 1 unit east and 1 unit north of Ayşe's position, which is already 2 units north of Ece. So, Mert is 3 units north and 1 unit east of Ece.

From point 4, we know Zeynep is north of Mert. This means Zeynep is 1 unit north of Mert's position, which is 3 units north and 1 unit east of Ece. So, Zeynep is 4 units north and 1 unit east of Ece.

From point 5, we know Seda is north of Zeynep. This means Seda is 1 unit north of Zeynep's position, which is 4 units north and 1 unit east of Ece. So, Seda is 5 units north and 1 unit east of Ece.

Since Seda is 5 units north and 1 unit east of Ece, we can conclude that Seda is northeast of Ece.

ANSWER: northeast
```

### `multi_hop_drift` (27 total)

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_005` | **Gold:** `S` | **Predicted:** `NW` (mismatch)

```text
To find the direction from Ece to Seda, we need to break down the given information step by step:

1. Elif is 1 unit southwest of Seda.
   This means Seda is at (0, 0) and Elif is at (-1, -1).

2. Zeynep is 1 unit south of Elif.
   This means Zeynep is at (-1, -2).

3. Ayşe is 1 unit east of Zeynep.
   This means Ayşe is at (-1, -2) + (1, 0) = (-1, -2).

4. Bora is 1 unit east of Ayşe.
   This means Bora is at (-1, -2) + (1, 0) = (-1, -2).

5. Ece is 1 unit northwest of Bora.
   This means Ece is at (-1, -2) + (-1, 1) = (-2, -1).

Now, we need to find the direction from Ece to Seda. We can do this by subtracting the coordinates of Ece from Seda:

(-2, -1) - (0, 0) = (-2, -1)

The direction from Ece to Seda is northwest.

ANSWER: northwest
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_006` | **Gold:** `W` | **Predicted:** `SE` (mismatch)

```text
To find the direction from Ece to Seda, we need to break down the given information step by step:

1. Okan is 1 unit west of Seda.
2. Deniz is 1 unit west of Okan.
3. Ayşe is 1 unit northwest of Deniz.
4. Ece is 1 unit south of Ayşe.

From point 1, we know Seda is east (since Okan is west of Seda). From point 2, we know Deniz is also east (since Okan is west of Deniz). From point 3, we know Ayşe is northwest of Deniz, which means Ayşe is also east (since Deniz is east). From point 4, we know Ece is south of Ayşe, which means Ece is south of east.

To find the direction from Ece to Seda, we need to subtract the south direction from the east direction. Since south is the opposite of north, subtracting south from east gives us southeast.

ANSWER: southeast
```

- **Model:** cosmos-turkish-llama-8b-dpo | **Condition:** `en_standard` | **Case:** `full_008` | **Gold:** `NW` | **Predicted:** `E` (mismatch)

```text
To find the direction from Deniz to Kaan, we need to break down the given information step by step:

1. Zeynep is 1 unit northeast of Kaan.
   This means Zeynep is 1 unit east and 1 unit north of Kaan.

2. Ayşe is 1 unit west of Zeynep.
   This means Ayşe is 1 unit west of Zeynep's position, which is 1 unit east and 1 unit north of Kaan. So, Ayşe is 1 unit west and 1 unit north of Kaan.

3. Ece is 1 unit northwest of Ayşe.
   This means Ece is 1 unit west and 1 unit north of Ayşe's position, which is 1 unit west and 1 unit north of Kaan. So, Ece is 2 units west and 2 units north of Kaan.

4. Elif is 1 unit southwest of Ece.
   This means Elif is 1 unit west and 1 unit south of Ece's position, which is 2 units west and 2 units north of Kaan. So, Elif is 3 units west and 1 unit north of Kaan.

5. Deniz is 1 unit north of Elif.
   This means Deniz is 1 unit north of Elif's position, which is 3 units west and 1 unit north of Kaan. So, Deniz is 3 units west and 2 units north of Kaan.

Now, we need to find the direction from Deniz to Kaan. Since Deniz is 3 units west and 2 units north of Kaan, we can find the direction by subtracting the west and north components:

   - West: 3 units (from Kaan) - 3 units (from Deniz) = 0 units west
   - North: 2 units (from Kaan) - 2 units (from Deniz) = 0 units north

Since both the west and north components are 0, the direction from Deniz to Kaan is:

ANSWER: east
```

