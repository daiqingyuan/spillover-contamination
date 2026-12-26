# E9 确认性实验新模板的审阅清单（v04）

2026-11-28。共 256 个新模板，编号 T101 到 T356，由 `scripts/llm_variants_templates_v02.py` 生成（SHA-256 `0bd7b04268533095`）。每个模板只有一种说法。下面每个模板给出第 0 个实例的题目和解答，以及第 1 个实例的题目和答案；这两个实例就是实验里的一对兄弟。模板尚未冻结。v03 的清单保留不改。

## 与 v03 相比的改动

逐题审阅之后改了 51 个模板，下面每个改过的模板标了“本版改动”。

1. **题意有歧义或数字不合常理（21 个）**：T127、T132、T141、T147、T149、T172、T201、T204、T205、T206、T213、T229、T231、T232、T250、T278、T279、T319、T340、T341、T343。改的是题目的说法（谁算在人数里、首尾算不算、问的是哪个量），T149 和 T250 改的是数字范围（付款的钞票张数恰好够付；一张对折的纸至少 4 页）。
2. **去掉解答用不到的数字（7 个）**：T154、T156、T302、T314、T322、T347、T354。现在 356 个自写模板里没有不参与计算的数字。
3. **加条件（5 个）**：T188、T259、T289、T311、T351。T188、T289 要求结果大于 1；T259 的车程数不超过调音数加 1；T311、T351 要求整除到每一箱、每一卷。
4. **措辞收紧（17 个）**：T104、T137、T189、T198、T222、T267、T276、T284、T294、T309、T310、T318、T320、T333、T339、T349、T353。
5. **T145 的一个数字范围**从 1 到 3 改为 2 到 4，使所有数字槽的最小值都不小于 2。

改动之后第 0、1 个实例的数字可能与 v03 不同（加了条件或改了范围的模板）。

## 程序已经核对过的内容

- 每一步算式的数值；每个算出的值都是正整数（除法整除）；答案是最后一步的值。
- 题目里包含全部数字槽和人名；每个数字槽都进入解答；一步只有一个算式。
- 第 0、1 个实例的名字不同，每个数字槽的数不同，答案不同；这两个实例里没有等于 1 的数字和算出的值。
- 与 GSM8K 全部 8,792 道题的比对：四词组重合比例最大 0.227（限度 0.25），最长相同词串 8 个词（限度 8）。
- 与现有 100 个模板的两种说法、以及新模板彼此之间的比对：重合比例最大 0.238，最长相同词串 8 个词，同样的限度。
- 三个分词器下的长度：A 格的目标（解答加答案）平均 57 到 80 个词元，最长 131 个，低于生成上限 160；整个片段最长 193 个词元，低于上限 256。
- 测试 `scripts/test_llm_variants_templates_v02.py`：6 项通过。

两个人名的模板 13 个：T116、T126、T165、T166、T176、T198、T219、T220、T221、T261、T262、T263、T264。步数分布：两步 106 个，三步 129 个，四步 21 个。

## T101

- 题目：Leila returns 5 library books that are each 6 days late. The fine is 15 cents per book for every late day. How many cents does Leila owe in fines?
- 解答：
    - Together the books are late by 5*6 = <<5*6=30>>30 days.
    - The fine comes to 30*15 = <<30*15=450>>450 cents.
    - #### 450
- 第 1 个实例：Lucy returns 8 library books that are each 5 days late. The fine is 25 cents per book for every late day. How many cents does Lucy owe in fines?（答案 1000）

## T102

- 题目：A paddling pool holds 300 litres. Caleb fills it with a bucket that carries 15 litres and has already emptied 5 full buckets into it. How many more buckets does he need to fill the pool?
- 解答：
    - The pool takes 300/15 = <<300/15=20>>20 buckets in all.
    - Caleb still needs 20-5 = <<20-5=15>>15 buckets.
    - #### 15
- 第 1 个实例：A paddling pool holds 120 litres. Fatima fills it with a bucket that carries 8 litres and has already emptied 6 full buckets into it. How many more buckets does she need to fill the pool?（答案 9）

## T103

- 题目：Paula takes 6 guitar lessons a month at $35 a lesson and rents a guitar for $25 a month. How much does she pay for 2 months of lessons and rental?
- 解答：
    - The lessons cost 6*35 = <<6*35=210>>210 dollars a month.
    - With the rental, one month costs 210+25 = <<210+25=235>>235 dollars.
    - For all the months Paula pays 235*2 = <<235*2=470>>470 dollars.
    - #### 470
- 第 1 个实例：Victor takes 3 guitar lessons a month at $28 a lesson and rents a guitar for $24 a month. How much does he pay for 3 months of lessons and rental?（答案 324）

## T104

- 本版改动：措辞。
- 题目：To get ready for a race, Mira runs 5 kilometres on each of 5 weekdays and 18 kilometres every Sunday, and rests on the other days. How many kilometres does she run in 7 weeks?
- 解答：
    - On the weekdays Mira runs 5*5 = <<5*5=25>>25 kilometres.
    - A full week adds up to 25+18 = <<25+18=43>>43 kilometres.
    - Over the weeks she runs 43*7 = <<43*7=301>>301 kilometres.
    - #### 301
- 第 1 个实例：To get ready for a race, Victor runs 6 kilometres on each of 3 weekdays and 19 kilometres every Sunday, and rests on the other days. How many kilometres does he run in 8 weeks?（答案 296）

## T105

- 题目：Ivan sews costumes for a school play. Each of the 7 costumes needs 8 buttons, and the buttons are sold on cards of 8. How many cards of buttons does Ivan have to buy?
- 解答：
    - The costumes need 7*8 = <<7*8=56>>56 buttons.
    - Ivan has to buy 56/8 = <<56/8=7>>7 cards.
    - #### 7
- 第 1 个实例：Nina sews costumes for a school play. Each of the 8 costumes needs 4 buttons, and the buttons are sold on cards of 4. How many cards of buttons does Nina have to buy?（答案 8）

## T106

- 题目：Naomi collects empty cans for 6 weeks and gathers 40 cans each week. The recycling centre pays 25 cents for every can. How many dollars does Naomi receive?
- 解答：
    - Naomi gathers 6*40 = <<6*40=240>>240 cans.
    - The cans are worth 240*25 = <<240*25=6000>>6000 cents.
    - In dollars that is 6000/100 = <<6000/100=60>>60.
    - #### 60
- 第 1 个实例：Liam collects empty cans for 8 weeks and gathers 80 cans each week. The recycling centre pays 5 cents for every can. How many dollars does Liam receive?（答案 32）

## T107

- 题目：The school bus that Irene drives has 9 rows of seats, and 5 pupils can sit in every row. On the morning run every pupil is seated and 9 places stay empty. How many pupils are on the bus?
- 解答：
    - The bus has 9*5 = <<9*5=45>>45 places.
    - The number of pupils on board is 45-9 = <<45-9=36>>36.
    - #### 36
- 第 1 个实例：The school bus that Nora drives has 14 rows of seats, and 3 pupils can sit in every row. On the morning run every pupil is seated and 8 places stay empty. How many pupils are on the bus?（答案 34）

## T108

- 题目：Stefan bakes 16 loaves of rye bread every day, and one loaf takes 500 grams of flour. How many kilograms of flour does he use in 3 days?
- 解答：
    - One day of baking takes 16*500 = <<16*500=8000>>8000 grams of flour.
    - Over the days that is 8000*3 = <<8000*3=24000>>24000 grams.
    - In kilograms Stefan uses 24000/1000 = <<24000/1000=24>>24.
    - #### 24
- 第 1 个实例：Amara bakes 8 loaves of rye bread every day, and one loaf takes 250 grams of flour. How many kilograms of flour does she use in 7 days?（答案 14）

## T109

- 题目：Anika leads 4 tours a day through a science museum, with 24 visitors on each tour. She works 7 days a week. How many visitors does Anika show around in a week?
- 解答：
    - In a day Anika shows around 4*24 = <<4*24=96>>96 visitors.
    - In a week that makes 96*7 = <<96*7=672>>672 visitors.
    - #### 672
- 第 1 个实例：Samir leads 6 tours a day through a science museum, with 12 visitors on each tour. He works 6 days a week. How many visitors does Samir show around in a week?（答案 432）

## T110

- 题目：On a long journey Elena writes 3 postcards a day for 9 days. Each postcard costs 75 cents and needs a stamp for 80 cents. How many cents does she spend on postcards and stamps?
- 解答：
    - Elena writes 3*9 = <<3*9=27>>27 postcards.
    - One posted card costs 75+80 = <<75+80=155>>155 cents.
    - In total she spends 27*155 = <<27*155=4185>>4185 cents.
    - #### 4185
- 第 1 个实例：On a long journey Tessa writes 5 postcards a day for 5 days. Each postcard costs 65 cents and needs a stamp for 60 cents. How many cents does she spend on postcards and stamps?（答案 3125）

## T111

- 题目：Before a rehearsal Priya sets out chairs for an orchestra: 4 rows of 7 chairs for the strings and 4 rows of 7 chairs for the winds. How many chairs does Priya set out?
- 解答：
    - The strings get 4*7 = <<4*7=28>>28 chairs.
    - The winds get 4*7 = <<4*7=28>>28 chairs.
    - Altogether Priya sets out 28+28 = <<28+28=56>>56 chairs.
    - #### 56
- 第 1 个实例：Before a rehearsal Elena sets out chairs for an orchestra: 6 rows of 6 chairs for the strings and 2 rows of 6 chairs for the winds. How many chairs does Elena set out?（答案 48）

## T112

- 题目：The electric car that Chloe drives uses 21 kilowatt-hours for every 100 kilometres, and charging costs 35 cents per kilowatt-hour. How many cents does the electricity for a trip of 200 kilometres cost?
- 解答：
    - The trip is 200/100 = <<200/100=2>>2 times 100 kilometres.
    - It uses 2*21 = <<2*21=42>>42 kilowatt-hours.
    - The electricity costs 42*35 = <<42*35=1470>>1470 cents.
    - #### 1470
- 第 1 个实例：The electric car that Jade drives uses 19 kilowatt-hours for every 100 kilometres, and charging costs 30 cents per kilowatt-hour. How many cents does the electricity for a trip of 800 kilometres cost?（答案 4560）

## T113

- 题目：Gavin orders 26 prints for a photo exhibition. 5 of them are large prints at $7 each, and all the others are small prints at $2 each. What does the whole order cost?
- 解答：
    - The number of small prints is 26-5 = <<26-5=21>>21.
    - The small prints cost 21*2 = <<21*2=42>>42 dollars.
    - The large prints cost 5*7 = <<5*7=35>>35 dollars.
    - The whole order costs 42+35 = <<42+35=77>>77 dollars.
    - #### 77
- 第 1 个实例：Finn orders 30 prints for a photo exhibition. 6 of them are large prints at $6 each, and all the others are small prints at $3 each. What does the whole order cost?（答案 108）

## T114

- 题目：The rowing club that Mateo coaches owns 7 boats that seat 4 rowers each and 2 boats for a single rower. How many rowers can be on the water at the same time?
- 解答：
    - The larger boats seat 7*4 = <<7*4=28>>28 rowers.
    - With the single boats, 28+2 = <<28+2=30>>30 rowers can be on the water.
    - #### 30
- 第 1 个实例：The rowing club that Maya coaches owns 4 boats that seat 8 rowers each and 4 boats for a single rower. How many rowers can be on the water at the same time?（答案 36）

## T115

- 题目：Farah downloads 12 episodes of a radio drama. Each episode takes up 70 megabytes, and her phone had 1800 megabytes free before the downloads. How many megabytes are free afterwards?
- 解答：
    - The episodes take up 12*70 = <<12*70=840>>840 megabytes.
    - Afterwards 1800-840 = <<1800-840=960>>960 megabytes are free.
    - #### 960
- 第 1 个实例：Tobias downloads 8 episodes of a radio drama. Each episode takes up 55 megabytes, and his phone had 1300 megabytes free before the downloads. How many megabytes are free afterwards?（答案 860）

## T116

- 题目：Ravi and Farah pick strawberries on a farm. Ravi fills 9 punnets an hour and Farah fills 7 punnets an hour. How many punnets do the two of them fill in 5 hours?
- 解答：
    - Together they fill 9+7 = <<9+7=16>>16 punnets an hour.
    - In the given time they fill 16*5 = <<16*5=80>>80 punnets.
    - #### 80
- 第 1 个实例：Malik and Daniel pick strawberries on a farm. Malik fills 8 punnets an hour and Daniel fills 4 punnets an hour. How many punnets do the two of them fill in 4 hours?（答案 48）

## T117

- 题目：Arjun gets $12 of pocket money every week and spends $6 of it. After how many weeks has he put aside the $72 that a skateboard costs?
- 解答：
    - Each week Arjun puts aside 12-6 = <<12-6=6>>6 dollars.
    - The number of weeks needed is 72/6 = <<72/6=12>>12.
    - #### 12
- 第 1 个实例：Elias gets $18 of pocket money every week and spends $4 of it. After how many weeks has he put aside the $84 that a skateboard costs?（答案 6）

## T118

- 题目：The canteen that Liam runs cooks 20 kilograms of rice a day. The rice is delivered in sacks of 10 kilograms. How many sacks does the canteen use up in 20 days?
- 解答：
    - In that time the canteen cooks 20*20 = <<20*20=400>>400 kilograms of rice.
    - That is 400/10 = <<400/10=40>>40 sacks.
    - #### 40
- 第 1 个实例：The canteen that Ingrid runs cooks 10 kilograms of rice a day. The rice is delivered in sacks of 25 kilograms. How many sacks does the canteen use up in 5 days?（答案 2）

## T119

- 题目：Elias folds paper cranes for a festival, 10 cranes every evening for 6 evenings. Then he threads them onto strings of 20 cranes. How many strings does Elias make?
- 解答：
    - Elias folds 10*6 = <<10*6=60>>60 cranes.
    - They make 60/20 = <<60/20=3>>3 strings.
    - #### 3
- 第 1 个实例：Dario folds paper cranes for a festival, 15 cranes every evening for 7 evenings. Then he threads them onto strings of 5 cranes. How many strings does Dario make?（答案 21）

## T120

- 题目：An old copier makes 17 copies a minute and a new one makes 34 copies a minute. Heidi runs both machines for 14 minutes. How many more copies does the new machine make than the old one?
- 解答：
    - Every minute the new machine makes 34-17 = <<34-17=17>>17 more copies.
    - Over the whole run it makes 17*14 = <<17*14=238>>238 more copies.
    - #### 238
- 第 1 个实例：An old copier makes 14 copies a minute and a new one makes 32 copies a minute. Jonas runs both machines for 15 minutes. How many more copies does the new machine make than the old one?（答案 270）

## T121

- 题目：The guest house that Pedro manages has 20 rooms, and every room gets 2 fresh towels a day. A laundry washes the towels in bags of 8 and charges $9 a bag. How much does one day of towels cost?
- 解答：
    - The rooms need 20*2 = <<20*2=40>>40 towels a day.
    - That fills 40/8 = <<40/8=5>>5 bags.
    - The laundry charges 5*9 = <<5*9=45>>45 dollars.
    - #### 45
- 第 1 个实例：The guest house that Nina manages has 12 rooms, and every room gets 4 fresh towels a day. A laundry washes the towels in bags of 6 and charges $8 a bag. How much does one day of towels cost?（答案 64）

## T122

- 题目：For a community garden Erin sets up 6 raised beds. A bed is filled with 6 bags of soil that cost $9 each, and its wooden frame costs $40. What does Erin spend in total?
- 解答：
    - The soil for one bed costs 6*9 = <<6*9=54>>54 dollars.
    - One finished bed costs 54+40 = <<54+40=94>>94 dollars.
    - All the beds cost 94*6 = <<94*6=564>>564 dollars.
    - #### 564
- 第 1 个实例：For a community garden Felix sets up 4 raised beds. A bed is filled with 3 bags of soil that cost $5 each, and its wooden frame costs $60. What does Felix spend in total?（答案 300）

## T123

- 题目：In a basketball game Irene makes 4 baskets worth 2 points each, 4 baskets worth 3 points each and 8 free throws worth 1 point each. How many points does she score?
- 解答：
    - The first kind of basket brings 4*2 = <<4*2=8>>8 points.
    - The second kind brings 4*3 = <<4*3=12>>12 points.
    - With the free throws Irene scores 8+12+8 = <<8+12+8=28>>28 points.
    - #### 28
- 第 1 个实例：In a basketball game Kira makes 6 baskets worth 2 points each, 6 baskets worth 3 points each and 6 free throws worth 1 point each. How many points does she score?（答案 36）

## T124

- 题目：The film club that Kira runs sells 43 tickets at $8 each for a screening. Renting the film costs $80 and the room costs $80. How much money is left over for the club?
- 解答：
    - The tickets bring in 43*8 = <<43*8=344>>344 dollars.
    - The costs add up to 80+80 = <<80+80=160>>160 dollars.
    - The club is left with 344-160 = <<344-160=184>>184 dollars.
    - #### 184
- 第 1 个实例：The film club that Leila runs sells 78 tickets at $5 each for a screening. Renting the film costs $90 and the room costs $60. How much money is left over for the club?（答案 240）

## T125

- 题目：A bamboo shoot in the garden of Bella is 20 centimetres tall and grows 8 centimetres every day. How tall is it, in centimetres, after 5 weeks?
- 解答：
    - The weeks have 5*7 = <<5*7=35>>35 days.
    - In that time the shoot grows 35*8 = <<35*8=280>>280 centimetres.
    - It is then 20+280 = <<20+280=300>>300 centimetres tall.
    - #### 300
- 第 1 个实例：A bamboo shoot in the garden of Liam is 56 centimetres tall and grows 4 centimetres every day. How tall is it, in centimetres, after 2 weeks?（答案 112）

## T126

- 题目：Ivan has 50 trading cards and Irene has 25. Then Irene gives 8 of her cards to Ivan. How many more cards than Irene does Ivan have now?
- 解答：
    - Ivan now has 50+8 = <<50+8=58>>58 cards.
    - Irene now has 25-8 = <<25-8=17>>17 cards.
    - The difference is 58-17 = <<58-17=41>>41 cards.
    - #### 41
- 第 1 个实例：Leila has 60 trading cards and Mira has 45. Then Mira gives 7 of her cards to Leila. How many more cards than Mira does Leila have now?（答案 29）

## T127

- 本版改动：题意或数字。
- 题目：The dairy where Bella works makes 40 litres of yoghurt and fills it into pots of 250 millilitres. A tray holds 4 pots. How many trays are filled?
- 解答：
    - The yoghurt is 40*1000 = <<40*1000=40000>>40000 millilitres.
    - That fills 40000/250 = <<40000/250=160>>160 pots.
    - The pots fill 160/4 = <<160/4=40>>40 trays.
    - #### 40
- 第 1 个实例：The dairy where Tobias works makes 30 litres of yoghurt and fills it into pots of 1000 millilitres. A tray holds 10 pots. How many trays are filled?（答案 3）

## T128

- 题目：An audiobook lasts 8 hours. Jamal listens to it for 30 minutes on the way to work and for 30 minutes on the way home. After how many working days has he heard the whole book?
- 解答：
    - The book lasts 8*60 = <<8*60=480>>480 minutes.
    - On a working day Jamal listens for 30+30 = <<30+30=60>>60 minutes.
    - The number of days needed is 480/60 = <<480/60=8>>8.
    - #### 8
- 第 1 个实例：An audiobook lasts 12 hours. Liam listens to it for 40 minutes on the way to work and for 20 minutes on the way home. After how many working days has he heard the whole book?（答案 12）

## T129

- 题目：Anika saws planks that are 180 centimetres long into pieces of 15 centimetres for nesting boxes. How many pieces does she get out of 3 planks?
- 解答：
    - One plank gives 180/15 = <<180/15=12>>12 pieces.
    - All the planks give 12*3 = <<12*3=36>>36 pieces.
    - #### 36
- 第 1 个实例：Arjun saws planks that are 210 centimetres long into pieces of 30 centimetres for nesting boxes. How many pieces does he get out of 7 planks?（答案 49）

## T130

- 题目：Dana empties a money box that holds 20 coins of 10 cents and 19 coins of 50 cents. How many cents were in the money box?
- 解答：
    - The smaller coins are worth 20*10 = <<20*10=200>>200 cents.
    - The larger coins are worth 19*50 = <<19*50=950>>950 cents.
    - The money box held 200+950 = <<200+950=1150>>1150 cents.
    - #### 1150
- 第 1 个实例：Freya empties a money box that holds 26 coins of 10 cents and 7 coins of 50 cents. How many cents were in the money box?（答案 610）

## T131

- 题目：At a lake Karl rents out canoes. Taking out a canoe costs $10, plus $5 for every hour on the water. A group takes 2 canoes for 2 hours. How much does the group pay?
- 解答：
    - The hours on the water cost 5*2 = <<5*2=10>>10 dollars for one canoe.
    - One canoe costs 10+10 = <<10+10=20>>20 dollars.
    - The group pays 20*2 = <<20*2=40>>40 dollars.
    - #### 40
- 第 1 个实例：At a lake Grace rents out canoes. Taking out a canoe costs $9, plus $6 for every hour on the water. A group takes 3 canoes for 3 hours. How much does the group pay?（答案 81）

## T132

- 本版改动：题意或数字。
- 题目：Lucas teaches a class of 27 pupils. For an experiment every pupil needs 4 test tubes, and 12 spare tubes are kept at the front. All of these tubes are stored in racks of 10. How many full racks do the tubes fill?
- 解答：
    - The pupils need 27*4 = <<27*4=108>>108 test tubes.
    - With the spare ones that is 108+12 = <<108+12=120>>120 tubes.
    - They fill 120/10 = <<120/10=12>>12 racks.
    - #### 12
- 第 1 个实例：Opal teaches a class of 20 pupils. For an experiment every pupil needs 2 test tubes, and 8 spare tubes are kept at the front. All of these tubes are stored in racks of 12. How many full racks do the tubes fill?（答案 4）

## T133

- 题目：The vet clinic where Marco works sees 11 dogs and 5 cats in one day. A visit takes 15 minutes for a dog and 12 minutes for a cat. How many minutes do all the visits take?
- 解答：
    - The dogs take 11*15 = <<11*15=165>>165 minutes.
    - The cats take 5*12 = <<5*12=60>>60 minutes.
    - All the visits take 165+60 = <<165+60=225>>225 minutes.
    - #### 225
- 第 1 个实例：The vet clinic where Chloe works sees 9 dogs and 9 cats in one day. A visit takes 20 minutes for a dog and 18 minutes for a cat. How many minutes do all the visits take?（答案 342）

## T134

- 题目：The stable that Grace looks after has 6 horses. Each horse eats 10 kilograms of hay a day, and one bale of hay weighs 20 kilograms. How many bales does the stable go through in 5 days?
- 解答：
    - The horses eat 6*10 = <<6*10=60>>60 kilograms of hay a day.
    - Over the days that is 60*5 = <<60*5=300>>300 kilograms.
    - The stable goes through 300/20 = <<300/20=15>>15 bales.
    - #### 15
- 第 1 个实例：The stable that Anika looks after has 7 horses. Each horse eats 12 kilograms of hay a day, and one bale of hay weighs 30 kilograms. How many bales does the stable go through in 10 days?（答案 28）

## T135

- 题目：Clara walks 3 dogs on each of the 5 weekdays and is paid $8 per dog for every walk. Out of this she spends $16 a week on dog treats. How much does she keep from one week?
- 解答：
    - One day of walks pays 3*8 = <<3*8=24>>24 dollars.
    - The 5 weekdays pay 24*5 = <<24*5=120>>120 dollars.
    - After the treats Clara keeps 120-16 = <<120-16=104>>104 dollars.
    - #### 104
- 第 1 个实例：Kenji walks 5 dogs on each of the 5 weekdays and is paid $6 per dog for every walk. Out of this he spends $13 a week on dog treats. How much does he keep from one week?（答案 137）

## T136

- 题目：Jamal cleans the windows of an office block with 4 floors. Every floor has 12 windows, and he gets through 8 windows an hour. How many hours does the whole block take?
- 解答：
    - The block has 4*12 = <<4*12=48>>48 windows.
    - The job takes 48/8 = <<48/8=6>>6 hours.
    - #### 6
- 第 1 个实例：Liam cleans the windows of an office block with 5 floors. Every floor has 18 windows, and he gets through 6 windows an hour. How many hours does the whole block take?（答案 15）

## T137

- 本版改动：措辞。
- 题目：Ivy tutors 8 pupils in mathematics, one pupil at a time. Each pupil comes 2 times a week, and one session lasts 30 minutes. How many hours does Ivy spend tutoring in a week?
- 解答：
    - In a week there are 8*2 = <<8*2=16>>16 sessions.
    - They last 16*30 = <<16*30=480>>480 minutes.
    - That is 480/60 = <<480/60=8>>8 hours.
    - #### 8
- 第 1 个实例：Maya tutors 5 pupils in mathematics, one pupil at a time. Each pupil comes 4 times a week, and one session lasts 60 minutes. How many hours does Maya spend tutoring in a week?（答案 20）

## T138

- 题目：After a concert Mei sells 23 T-shirts at $16 each and 15 posters at $6 each. The venue takes $120 for the stand. How much money does Mei keep?
- 解答：
    - The T-shirts bring in 23*16 = <<23*16=368>>368 dollars.
    - The posters bring in 15*6 = <<15*6=90>>90 dollars.
    - Together the sales come to 368+90 = <<368+90=458>>458 dollars.
    - After the fee for the stand Mei keeps 458-120 = <<458-120=338>>338 dollars.
    - #### 338
- 第 1 个实例：After a concert Sofia sells 27 T-shirts at $15 each and 10 posters at $9 each. The venue takes $80 for the stand. How much money does Sofia keep?（答案 415）

## T139

- 题目：At a funfair Otto buys 42 tokens. A ride on the big wheel takes 5 tokens and a ride on the dodgems takes 3 tokens. After 3 rides on the big wheel, how many dodgem rides can he still pay for if he uses up all the tokens?
- 解答：
    - The rides on the big wheel take 5*3 = <<5*3=15>>15 tokens.
    - That leaves 42-15 = <<42-15=27>>27 tokens.
    - They pay for 27/3 = <<27/3=9>>9 dodgem rides.
    - #### 9
- 第 1 个实例：At a funfair Fatima buys 56 tokens. A ride on the big wheel takes 4 tokens and a ride on the dodgems takes 2 tokens. After 4 rides on the big wheel, how many dodgem rides can she still pay for if she uses up all the tokens?（答案 20）

## T140

- 题目：Liam goes bowling in a group of 5 people. A game costs $9 per person, and hiring shoes costs $2 per person for the whole evening. The group plays 3 games. What does the evening cost the group?
- 解答：
    - The games cost each person 9*3 = <<9*3=27>>27 dollars.
    - With the shoes each person pays 27+2 = <<27+2=29>>29 dollars.
    - The group pays 29*5 = <<29*5=145>>145 dollars.
    - #### 145
- 第 1 个实例：Pedro goes bowling in a group of 7 people. A game costs $6 per person, and hiring shoes costs $4 per person for the whole evening. The group plays 4 games. What does the evening cost the group?（答案 196）

## T141

- 本版改动：题意或数字。
- 题目：A gym charges a joining fee of $55, paid once, plus $33 for every month of membership. Mira joins for 10 months and also pays $12 once for a locker key. How much does she pay the gym in all?
- 解答：
    - The monthly payments add up to 33*10 = <<33*10=330>>330 dollars.
    - In all Mira pays 55+330+12 = <<55+330+12=397>>397 dollars.
    - #### 397
- 第 1 个实例：A gym charges a joining fee of $50, paid once, plus $37 for every month of membership. Hamid joins for 6 months and also pays $18 once for a locker key. How much does he pay the gym in all?（答案 290）

## T142

- 题目：Sofia leaves 8 lamps of 100 watts each switched on for 6 hours. How many watt-hours of energy do the lamps use in that time?
- 解答：
    - Together the lamps draw 8*100 = <<8*100=800>>800 watts.
    - In that time they use 800*6 = <<800*6=4800>>4800 watt-hours.
    - #### 4800
- 第 1 个实例：Leila leaves 7 lamps of 40 watts each switched on for 3 hours. How many watt-hours of energy do the lamps use in that time?（答案 840）

## T143

- 题目：The household of Nina used to need 340 litres of water a day. A new shower head saves 60 litres every day. How many litres does the household need for 23 days with the new shower head?
- 解答：
    - With the new shower head a day takes 340-60 = <<340-60=280>>280 litres.
    - For all the days the household needs 280*23 = <<280*23=6440>>6440 litres.
    - #### 6440
- 第 1 个实例：The household of Otto used to need 360 litres of water a day. A new shower head saves 25 litres every day. How many litres does the household need for 9 days with the new shower head?（答案 3015）

## T144

- 题目：For a school fair Liam bakes 5 trays of brownies and cuts every tray into 16 squares. The squares sell for $2 each, and at the end 9 squares are left over. How much money does Liam take in?
- 解答：
    - Liam cuts 5*16 = <<5*16=80>>80 squares.
    - Of these 80-9 = <<80-9=71>>71 are sold.
    - They bring in 71*2 = <<71*2=142>>142 dollars.
    - #### 142
- 第 1 个实例：For a school fair Marco bakes 3 trays of brownies and cuts every tray into 12 squares. The squares sell for $4 each, and at the end 7 squares are left over. How much money does Marco take in?（答案 116）

## T145

- 本版改动：数字范围。
- 题目：At a yard sale Dana sells 20 comic books for $3 each and 2 board games for $8 each. She gives a quarter of the money to her sister. How many dollars does the sister get?
- 解答：
    - The comic books bring in 20*3 = <<20*3=60>>60 dollars.
    - The board games bring in 2*8 = <<2*8=16>>16 dollars.
    - The sale brings in 60+16 = <<60+16=76>>76 dollars.
    - The sister gets 76/4 = <<76/4=19>>19 dollars.
    - #### 19
- 第 1 个实例：At a yard sale Paula sells 11 comic books for $2 each and 5 board games for $6 each. She gives a quarter of the money to her sister. How many dollars does the sister get?（答案 13）

## T146

- 题目：Ivy decorates a hall with 5 balloon arches. Every arch takes 30 balloons, and the shop sells balloons in bags of 50. How many bags does Ivy need?
- 解答：
    - The arches take 5*30 = <<5*30=150>>150 balloons.
    - Ivy needs 150/50 = <<150/50=3>>3 bags.
    - #### 3
- 第 1 个实例：Jamal decorates a hall with 8 balloon arches. Every arch takes 50 balloons, and the shop sells balloons in bags of 25. How many bags does Jamal need?（答案 16）

## T147

- 本版改动：题意或数字。
- 题目：Rosa makes sandwiches for 12 people at a picnic. Each of them gets 2 sandwiches, a sandwich is made from 2 slices of bread, and a loaf has 24 slices. How many loaves does Rosa use up?
- 解答：
    - Rosa makes 12*2 = <<12*2=24>>24 sandwiches.
    - They take 24*2 = <<24*2=48>>48 slices of bread.
    - That is 48/24 = <<48/24=2>>2 loaves.
    - #### 2
- 第 1 个实例：Elias makes sandwiches for 15 people at a picnic. Each of them gets 4 sandwiches, a sandwich is made from 2 slices of bread, and a loaf has 20 slices. How many loaves does Elias use up?（答案 6）

## T148

- 题目：For a flight Arjun may check in a bag of at most 26 kilograms. His empty suitcase weighs 4 kilograms, and he packs 5 parcels of 2 kilograms each into it. How many kilograms below the limit is the packed suitcase?
- 解答：
    - The parcels weigh 5*2 = <<5*2=10>>10 kilograms.
    - The packed suitcase weighs 4+10 = <<4+10=14>>14 kilograms.
    - It is 26-14 = <<26-14=12>>12 kilograms below the limit.
    - #### 12
- 第 1 个实例：For a flight Ingrid may check in a bag of at most 25 kilograms. Her empty suitcase weighs 3 kilograms, and she packs 4 parcels of 4 kilograms each into it. How many kilograms below the limit is the packed suitcase?（答案 6）

## T149

- 本版改动：题意或数字。
- 题目：On holiday Olivia buys 5 fridge magnets at $6 each and a carved mask for $25. She hands over 3 notes of $20. How much change does she get back?
- 解答：
    - The magnets cost 5*6 = <<5*6=30>>30 dollars.
    - With the mask the bill is 30+25 = <<30+25=55>>55 dollars.
    - Olivia hands over 3*20 = <<3*20=60>>60 dollars.
    - The change is 60-55 = <<60-55=5>>5 dollars.
    - #### 5
- 第 1 个实例：On holiday Amara buys 8 fridge magnets at $5 each and a carved mask for $22. She hands over 4 notes of $20. How much change does she get back?（答案 18）

## T150

- 题目：The memory card in the camera of Jade has room for 1500 pictures. On a safari she takes 60 pictures on each of 4 days. How many more pictures fit on the card after the safari?
- 解答：
    - On the safari Jade takes 60*4 = <<60*4=240>>240 pictures.
    - The card still has room for 1500-240 = <<1500-240=1260>>1260 pictures.
    - #### 1260
- 第 1 个实例：The memory card in the camera of Mira has room for 1300 pictures. On a safari she takes 90 pictures on each of 5 days. How many more pictures fit on the card after the safari?（答案 850）

## T151

- 题目：Samir records a history podcast. One episode runs for 20 minutes, and for every minute of an episode he needs 2 minutes of editing. How many hours does he spend editing 3 episodes?
- 解答：
    - Editing one episode takes 20*2 = <<20*2=40>>40 minutes.
    - Editing all the episodes takes 40*3 = <<40*3=120>>120 minutes.
    - That is 120/60 = <<120/60=2>>2 hours.
    - #### 2
- 第 1 个实例：Leila records a history podcast. One episode runs for 30 minutes, and for every minute of an episode she needs 3 minutes of editing. How many hours does she spend editing 4 episodes?（答案 6）

## T152

- 题目：Elias writes a weekly column of 900 words for a local paper and is paid 10 cents a word. How many dollars does he earn with 7 columns?
- 解答：
    - One column pays 900*10 = <<900*10=9000>>9000 cents.
    - All the columns pay 9000*7 = <<9000*7=63000>>63000 cents.
    - In dollars Elias earns 63000/100 = <<63000/100=630>>630.
    - #### 630
- 第 1 个实例：Omar writes a weekly column of 800 words for a local paper and is paid 25 cents a word. How many dollars does he earn with 4 columns?（答案 800）

## T153

- 题目：Leila lays the track for a model railway from 10 straight pieces that are 15 centimetres long and 12 curved pieces that are 12 centimetres long. How many centimetres of track is that?
- 解答：
    - The straight pieces measure 10*15 = <<10*15=150>>150 centimetres.
    - The curved pieces measure 12*12 = <<12*12=144>>144 centimetres.
    - The whole track measures 150+144 = <<150+144=294>>294 centimetres.
    - #### 294
- 第 1 个实例：Hannah lays the track for a model railway from 14 straight pieces that are 22 centimetres long and 13 curved pieces that are 14 centimetres long. How many centimetres of track is that?（答案 490）

## T154

- 本版改动：去掉用不到的数字。
- 题目：In a draughts league Quentin wins 9 games and draws 3 games. A win is worth 3 points and a draw is worth 1 point. With how many points does Quentin finish?
- 解答：
    - The wins are worth 9*3 = <<9*3=27>>27 points.
    - With the draws Quentin finishes with 27+3 = <<27+3=30>>30 points.
    - #### 30
- 第 1 个实例：In a draughts league Sofia wins 8 games and draws 5 games. A win is worth 3 points and a draw is worth 1 point. With how many points does Sofia finish?（答案 29）

## T155

- 题目：For a training session the tennis coach Irene opens 11 tubes with 3 balls in each. When the session is over, 7 balls cannot be found. How many balls go back into the store room?
- 解答：
    - The tubes held 11*3 = <<11*3=33>>33 balls.
    - The number that goes back is 33-7 = <<33-7=26>>26.
    - #### 26
- 第 1 个实例：For a training session the tennis coach Anika opens 9 tubes with 4 balls in each. When the session is over, 6 balls cannot be found. How many balls go back into the store room?（答案 30）

## T156

- 本版改动：去掉用不到的数字。
- 题目：Every week Kira hits 4 buckets of balls at a golf driving range. A bucket costs $7. How much does she spend at the driving range in 8 weeks?
- 解答：
    - One week costs 4*7 = <<4*7=28>>28 dollars.
    - Over the weeks Kira spends 28*8 = <<28*8=224>>224 dollars.
    - #### 224
- 第 1 个实例：Every week Farah hits 2 buckets of balls at a golf driving range. A bucket costs $10. How much does she spend at the driving range in 5 weeks?（答案 100）

## T157

- 题目：Every morning Olivia skips rope for 5 minutes at a pace of 130 skips a minute. How many skips does she do in a week of 7 mornings?
- 解答：
    - One morning comes to 5*130 = <<5*130=650>>650 skips.
    - A week comes to 650*7 = <<650*7=4550>>4550 skips.
    - #### 4550
- 第 1 个实例：Every morning Erin skips rope for 7 minutes at a pace of 80 skips a minute. How many skips does she do in a week of 7 mornings?（答案 3920）

## T158

- 题目：Karl wants to reach 11500 steps a day. He walks 2700 steps to the office and just as many back, and another 700 steps at lunchtime. How many steps are then still missing?
- 解答：
    - The way to the office and back is 2700*2 = <<2700*2=5400>>5400 steps.
    - With lunchtime that makes 5400+700 = <<5400+700=6100>>6100 steps.
    - Still missing are 11500-6100 = <<11500-6100=5400>>5400 steps.
    - #### 5400
- 第 1 个实例：Aaron wants to reach 11000 steps a day. He walks 1500 steps to the office and just as many back, and another 1300 steps at lunchtime. How many steps are then still missing?（答案 6700）

## T159

- 题目：Opal drinks 7 glasses of water a day, and one glass holds 300 millilitres. How many litres of water does she drink in 10 days?
- 解答：
    - In a day Opal drinks 7*300 = <<7*300=2100>>2100 millilitres.
    - Over the days that is 2100*10 = <<2100*10=21000>>21000 millilitres.
    - In litres that is 21000/1000 = <<21000/1000=21>>21.
    - #### 21
- 第 1 个实例：Elena drinks 8 glasses of water a day, and one glass holds 200 millilitres. How many litres of water does she drink in 5 days?（答案 8）

## T160

- 题目：The rain gauge in the garden of Kenji already holds 13 millimetres of rain. Then 3 millimetres fall on each of the next 6 days, and nobody empties the gauge. How many millimetres does it show in the end?
- 解答：
    - In those days 3*6 = <<3*6=18>>18 millimetres fall.
    - In the end the gauge shows 13+18 = <<13+18=31>>31 millimetres.
    - #### 31
- 第 1 个实例：The rain gauge in the garden of Ravi already holds 11 millimetres of rain. Then 4 millimetres fall on each of the next 4 days, and nobody empties the gauge. How many millimetres does it show in the end?（答案 27）

## T161

- 题目：Nora counts water birds at a reservoir on 5 mornings. Every morning she notes 25 ducks and 20 geese. How many birds does she note in total?
- 解答：
    - Every morning Nora notes 25+20 = <<25+20=45>>45 birds.
    - In total that is 45*5 = <<45*5=225>>225 birds.
    - #### 225
- 第 1 个实例：Mira counts water birds at a reservoir on 4 mornings. Every morning she notes 38 ducks and 19 geese. How many birds does she note in total?（答案 228）

## T162

- 题目：Liam prepares microscope slides for a biology class of 24 pupils. Every pupil is to get 2 slides, and 16 slides are already finished. How many slides does Liam still have to prepare?
- 解答：
    - The class needs 24*2 = <<24*2=48>>48 slides.
    - Still to prepare are 48-16 = <<48-16=32>>32 slides.
    - #### 32
- 第 1 个实例：Tessa prepares microscope slides for a biology class of 20 pupils. Every pupil is to get 3 slides, and 31 slides are already finished. How many slides does Tessa still have to prepare?（答案 29）

## T163

- 题目：Lucy mixes a cleaning solution with 20 millilitres of concentrate for every litre of water. How many millilitres of concentrate go into 8 buckets that each hold 11 litres of water?
- 解答：
    - The buckets hold 8*11 = <<8*11=88>>88 litres of water.
    - They take 88*20 = <<88*20=1760>>1760 millilitres of concentrate.
    - #### 1760
- 第 1 个实例：Naomi mixes a cleaning solution with 40 millilitres of concentrate for every litre of water. How many millilitres of concentrate go into 4 buckets that each hold 10 litres of water?（答案 1600）

## T164

- 题目：A metronome ticks 76 times a minute. Otto practises the violin with it for 15 minutes in the morning and 30 minutes in the evening. How many ticks does he hear on such a day?
- 解答：
    - In a day Otto practises for 15+30 = <<15+30=45>>45 minutes.
    - In that time the metronome ticks 45*76 = <<45*76=3420>>3420 times.
    - #### 3420
- 第 1 个实例：A metronome ticks 88 times a minute. Pavel practises the violin with it for 30 minutes in the morning and 20 minutes in the evening. How many ticks does he hear on such a day?（答案 4400）

## T165

- 题目：Olivia is 170 centimetres tall. Ivan is 9 centimetres shorter than Olivia, and the little brother of Ivan is 26 centimetres shorter than Ivan. How tall, in centimetres, is the little brother?
- 解答：
    - Ivan is 170-9 = <<170-9=161>>161 centimetres tall.
    - The little brother is 161-26 = <<161-26=135>>135 centimetres tall.
    - #### 135
- 第 1 个实例：Grace is 177 centimetres tall. Karl is 10 centimetres shorter than Grace, and the little brother of Karl is 40 centimetres shorter than Karl. How tall, in centimetres, is the little brother?（答案 127）

## T166

- 题目：Heidi sells 11 raffle tickets for the sports club, and Jonas manages to sell 4 times that number. Every ticket costs $4. How many dollars do all of these tickets bring in?
- 解答：
    - Jonas sells 11*4 = <<11*4=44>>44 tickets.
    - Together they sell 11+44 = <<11+44=55>>55 tickets.
    - The tickets raise 55*4 = <<55*4=220>>220 dollars.
    - #### 220
- 第 1 个实例：Leon sells 15 raffle tickets for the sports club, and Liam manages to sell 3 times that number. Every ticket costs $5. How many dollars do all of these tickets bring in?（答案 300）

## T167

- 题目：Ravi jogs around the edge of a rectangular sports field, 85 metres along each long side and 70 metres along each short side. How many metres does he cover in 8 rounds?
- 解答：
    - One long side and one short side together are 85+70 = <<85+70=155>>155 metres.
    - One round is 155*2 = <<155*2=310>>310 metres.
    - All the rounds come to 310*8 = <<310*8=2480>>2480 metres.
    - #### 2480
- 第 1 个实例：Kofi jogs around the edge of a rectangular sports field, 80 metres along each long side and 50 metres along each short side. How many metres does he cover in 4 rounds?（答案 1040）

## T168

- 题目：Jamal lays new carpet in a room that measures 5 metres by 4 metres. The carpet costs $26 per square metre. What does the carpet for the room cost?
- 解答：
    - The floor has 5*4 = <<5*4=20>>20 square metres.
    - The carpet costs 20*26 = <<20*26=520>>520 dollars.
    - #### 520
- 第 1 个实例：Quentin lays new carpet in a room that measures 6 metres by 5 metres. The carpet costs $23 per square metre. What does the carpet for the room cost?（答案 690）

## T169

- 题目：The river boat that Rosa steers goes 24 kilometres downstream at 12 kilometres per hour. Against the current the way back takes 3 hours longer than the way down. How many hours does the boat need for both ways?
- 解答：
    - The way down takes 24/12 = <<24/12=2>>2 hours.
    - The way back takes 2+3 = <<2+3=5>>5 hours.
    - Both ways take 2+5 = <<2+5=7>>7 hours.
    - #### 7
- 第 1 个实例：The river boat that Liam steers goes 36 kilometres downstream at 6 kilometres per hour. Against the current the way back takes 4 hours longer than the way down. How many hours does the boat need for both ways?（答案 16）

## T170

- 题目：Gemma is paid $14 an hour for the 40 regular hours of a week and $29 for every hour of overtime. Last week she worked all the regular hours and 2 hours of overtime. How much did she earn last week?
- 解答：
    - The regular hours paid 14*40 = <<14*40=560>>560 dollars.
    - The overtime paid 29*2 = <<29*2=58>>58 dollars.
    - Last week Gemma earned 560+58 = <<560+58=618>>618 dollars.
    - #### 618
- 第 1 个实例：Caleb is paid $15 an hour for the 38 regular hours of a week and $25 for every hour of overtime. Last week he worked all the regular hours and 4 hours of overtime. How much did he earn last week?（答案 670）

## T171

- 题目：In one evening Jamal waits on 16 tables, and every table leaves a tip of $6. The tips are shared equally between Jamal and 2 colleagues in the kitchen. How many dollars does each person get?
- 解答：
    - The tips come to 16*6 = <<16*6=96>>96 dollars.
    - They are shared between 2+1 = <<2+1=3>>3 people.
    - Each person gets 96/3 = <<96/3=32>>32 dollars.
    - #### 32
- 第 1 个实例：In one evening Naomi waits on 12 tables, and every table leaves a tip of $5. The tips are shared equally between Naomi and 5 colleagues in the kitchen. How many dollars does each person get?（答案 10）

## T172

- 本版改动：题意或数字。
- 题目：Anika buys 38 scarves from a wholesaler for $7 apiece and sells all of them at a weekend market for $15 each. How much profit does she make?
- 解答：
    - On one scarf Anika makes 15-7 = <<15-7=8>>8 dollars.
    - On all of them the profit is 8*38 = <<8*38=304>>304 dollars.
    - #### 304
- 第 1 个实例：Mateo buys 26 scarves from a wholesaler for $8 apiece and sells all of them at a weekend market for $18 each. How much profit does he make?（答案 260）

## T173

- 题目：A tent is priced at $105. At the end of the season the price is cut by one third. Ingrid buys 3 tents for a youth group at the lower price. How much does she pay?
- 解答：
    - The price is cut by 105/3 = <<105/3=35>>35 dollars.
    - A tent then costs 105-35 = <<105-35=70>>70 dollars.
    - For the tents Ingrid pays 70*3 = <<70*3=210>>210 dollars.
    - #### 210
- 第 1 个实例：A tent is priced at $60. At the end of the season the price is cut by one third. Aisha buys 4 tents for a youth group at the lower price. How much does she pay?（答案 160）

## T174

- 题目：The school where Erin teaches has 800 pupils, and 40% of them come by bicycle. One bicycle stand holds 20 bicycles. How many stands are needed so that every bicycle has a place?
- 解答：
    - The number of pupils who come by bicycle is 800*40/100 = <<800*40/100=320>>320.
    - They need 320/20 = <<320/20=16>>16 stands.
    - #### 16
- 第 1 个实例：The school where Victor teaches has 400 pupils, and 30% of them come by bicycle. One bicycle stand holds 10 bicycles. How many stands are needed so that every bicycle has a place?（答案 12）

## T175

- 题目：Jonas follows a series that has 22 episodes of 60 minutes each. He has seen 6 episodes so far. How many hours of the series does he still have ahead?
- 解答：
    - Still ahead are 22-6 = <<22-6=16>>16 episodes.
    - They run for 16*60 = <<16*60=960>>960 minutes.
    - That is 960/60 = <<960/60=16>>16 hours.
    - #### 16
- 第 1 个实例：Lena follows a series that has 17 episodes of 30 minutes each. She has seen 5 episodes so far. How many hours of the series does she still have ahead?（答案 6）

## T176

- 题目：Jamal and Freya buy a used sailing dinghy for $1700 and spend another $160 on repairs. They split everything equally. How much does each of them pay?
- 解答：
    - Dinghy and repairs cost 1700+160 = <<1700+160=1860>>1860 dollars.
    - Each of them pays 1860/2 = <<1860/2=930>>930 dollars.
    - #### 930
- 第 1 个实例：Jade and Anika buy a used sailing dinghy for $1300 and spend another $200 on repairs. They split everything equally. How much does each of them pay?（答案 750）

## T177

- 题目：Lucas loads a trailer with 7 sacks of cement that weigh 40 kilograms each and 7 bags of sand that weigh 10 kilograms each. The trailer is allowed to carry 700 kilograms. How many more kilograms could it take?
- 解答：
    - The cement weighs 7*40 = <<7*40=280>>280 kilograms.
    - The sand weighs 7*10 = <<7*10=70>>70 kilograms.
    - The load weighs 280+70 = <<280+70=350>>350 kilograms.
    - The trailer could take 700-350 = <<700-350=350>>350 kilograms more.
    - #### 350
- 第 1 个实例：Karl loads a trailer with 5 sacks of cement that weigh 20 kilograms each and 10 bags of sand that weigh 15 kilograms each. The trailer is allowed to carry 650 kilograms. How many more kilograms could it take?（答案 400）

## T178

- 题目：The fishing boat of Hannah burns 13 litres of diesel an hour, and a day at sea lasts 6 hours. Diesel costs $2 a litre. What does the diesel for 3 days at sea cost?
- 解答：
    - One day at sea burns 13*6 = <<13*6=78>>78 litres.
    - All the days burn 78*3 = <<78*3=234>>234 litres.
    - The diesel costs 234*2 = <<234*2=468>>468 dollars.
    - #### 468
- 第 1 个实例：The fishing boat of Rafael burns 14 litres of diesel an hour, and a day at sea lasts 9 hours. Diesel costs $4 a litre. What does the diesel for 5 days at sea cost?（答案 2520）

## T179

- 题目：Mira lays a wall mosaic of 19 rows with 16 little tiles in every row. 75 of the tiles are blue and all the others are white. A white tile costs 8 cents. How many cents do the white tiles cost?
- 解答：
    - The mosaic has 19*16 = <<19*16=304>>304 tiles.
    - Of these 304-75 = <<304-75=229>>229 are white.
    - The white tiles cost 229*8 = <<229*8=1832>>1832 cents.
    - #### 1832
- 第 1 个实例：Malik lays a wall mosaic of 13 rows with 23 little tiles in every row. 45 of the tiles are blue and all the others are white. A white tile costs 15 cents. How many cents do the white tiles cost?（答案 3810）

## T180

- 题目：Finn buys 3 packets of carrot seed with 175 seeds in each packet. He sows 7 rows and puts 20 seeds into every row. How many seeds does he have left over?
- 解答：
    - The packets hold 175*3 = <<175*3=525>>525 seeds.
    - The rows take 7*20 = <<7*20=140>>140 seeds.
    - Left over are 525-140 = <<525-140=385>>385 seeds.
    - #### 385
- 第 1 个实例：Hannah buys 4 packets of carrot seed with 225 seeds in each packet. She sows 8 rows and puts 25 seeds into every row. How many seeds does she have left over?（答案 700）

## T181

- 题目：Jamal marks 36 test papers. Every paper has 9 questions, and marking one question takes 40 seconds. How many minutes does Jamal need for all the papers?
- 解答：
    - There are 36*9 = <<36*9=324>>324 questions to mark.
    - They take 324*40 = <<324*40=12960>>12960 seconds.
    - That is 12960/60 = <<12960/60=216>>216 minutes.
    - #### 216
- 第 1 个实例：Kenji marks 32 test papers. Every paper has 8 questions, and marking one question takes 45 seconds. How many minutes does Kenji need for all the papers?（答案 192）

## T182

- 题目：The cafeteria that Daniel manages serves 240 lunches on each of the 5 school days of a week. Every lunch comes with 150 grams of vegetables. How many kilograms of vegetables does the cafeteria need for a week?
- 解答：
    - In a week the cafeteria serves 240*5 = <<240*5=1200>>1200 lunches.
    - They come with 1200*150 = <<1200*150=180000>>180000 grams of vegetables.
    - In kilograms that is 180000/1000 = <<180000/1000=180>>180.
    - #### 180
- 第 1 个实例：The cafeteria that Malik manages serves 120 lunches on each of the 5 school days of a week. Every lunch comes with 100 grams of vegetables. How many kilograms of vegetables does the cafeteria need for a week?（答案 60）

## T183

- 题目：The town library where Lucas works lends out 170 books on each of the 5 weekdays and 210 books on Saturday. On Sunday it is closed. How many books does it lend out in 4 weeks?
- 解答：
    - On the weekdays it lends out 170*5 = <<170*5=850>>850 books.
    - A whole week comes to 850+210 = <<850+210=1060>>1060 books.
    - Over the weeks it lends out 1060*4 = <<1060*4=4240>>4240 books.
    - #### 4240
- 第 1 个实例：The town library where Nina works lends out 160 books on each of the 5 weekdays and 260 books on Saturday. On Sunday it is closed. How many books does it lend out in 2 weeks?（答案 2120）

## T184

- 题目：The book club that Karl leads picks a novel with 42 chapters. The members read 3 chapters a week and afterwards spend 2 more weeks talking about the book. How many weeks does the club spend on the novel?
- 解答：
    - Reading takes 42/3 = <<42/3=14>>14 weeks.
    - With the talks the club spends 14+2 = <<14+2=16>>16 weeks on the novel.
    - #### 16
- 第 1 个实例：The book club that Stefan leads picks a novel with 30 chapters. The members read 6 chapters a week and afterwards spend 3 more weeks talking about the book. How many weeks does the club spend on the novel?（答案 8）

## T185

- 题目：The robotics club that Otto leads enters 4 robots in a contest. Every robot runs on 6 batteries, and fresh batteries go in on each of the 3 contest days. Batteries come in packs of 8. How many packs does the club use?
- 解答：
    - One day takes 4*6 = <<4*6=24>>24 batteries.
    - The whole contest takes 24*3 = <<24*3=72>>72 batteries.
    - That is 72/8 = <<72/8=9>>9 packs.
    - #### 9
- 第 1 个实例：The robotics club that Leila leads enters 9 robots in a contest. Every robot runs on 8 batteries, and fresh batteries go in on each of the 4 contest days. Batteries come in packs of 12. How many packs does the club use?（答案 24）

## T186

- 题目：Dana writes a program that checks 16 files every second. How many files does it check in a run of 2 minutes and 50 seconds?
- 解答：
    - The run lasts 2*60+50 = <<2*60+50=170>>170 seconds.
    - In that time the program checks 170*16 = <<170*16=2720>>2720 files.
    - #### 2720
- 第 1 个实例：Felix writes a program that checks 22 files every second. How many files does it check in a run of 4 minutes and 20 seconds?（答案 5720）

## T187

- 题目：At the summer camp that Pedro directs, 48 children sleep in tents, 6 children to a tent. Every tent is held down by 10 pegs. How many pegs does the camp need?
- 解答：
    - The camp puts up 48/6 = <<48/6=8>>8 tents.
    - They need 8*10 = <<8*10=80>>80 pegs.
    - #### 80
- 第 1 个实例：At the summer camp that Tobias directs, 96 children sleep in tents, 4 children to a tent. Every tent is held down by 8 pegs. How many pegs does the camp need?（答案 192）

## T188

- 本版改动：加条件。
- 题目：Caleb organises a beach clean-up with 30 helpers. Each helper fills 3 bags, and a full bag weighs 10 kilograms. The council lorry takes away 150 kilograms on every trip. How many trips does the lorry make?
- 解答：
    - The helpers fill 30*3 = <<30*3=90>>90 bags.
    - The bags weigh 90*10 = <<90*10=900>>900 kilograms.
    - The lorry makes 900/150 = <<900/150=6>>6 trips.
    - #### 6
- 第 1 个实例：Quentin organises a beach clean-up with 20 helpers. Each helper fills 2 bags, and a full bag weighs 5 kilograms. The council lorry takes away 100 kilograms on every trip. How many trips does the lorry make?（答案 2）

## T189

- 本版改动：措辞。
- 题目：The allotment site that Ingrid manages is divided into 42 plots. 5 plots are given to a primary school free of charge, and all the other plots are rented out for $60 a year each. How much does the site collect in a year?
- 解答：
    - The plots that are paid for number 42-5 = <<42-5=37>>37.
    - They bring in 37*60 = <<37*60=2220>>2220 dollars.
    - #### 2220
- 第 1 个实例：The allotment site that Julia manages is divided into 46 plots. 6 plots are given to a primary school free of charge, and all the other plots are rented out for $40 a year each. How much does the site collect in a year?（答案 1600）

## T190

- 题目：The pet shop where Clara works sells goldfish for $2 each and glass bowls for $9 each. A nursery buys 5 bowls and 4 goldfish for every bowl. What does the nursery pay?
- 解答：
    - The nursery buys 5*4 = <<5*4=20>>20 goldfish.
    - The goldfish cost 20*2 = <<20*2=40>>40 dollars.
    - The bowls cost 5*9 = <<5*9=45>>45 dollars.
    - The nursery pays 40+45 = <<40+45=85>>85 dollars.
    - #### 85
- 第 1 个实例：The pet shop where Jamal works sells goldfish for $3 each and glass bowls for $12 each. A nursery buys 6 bowls and 5 goldfish for every bowl. What does the nursery pay?（答案 162）

## T191

- 题目：Jamal stacks toy bricks into a display. The bottom layer has 45 bricks, and each layer has 9 bricks fewer than the layer under it. How many bricks are in the three lowest layers together?
- 解答：
    - The second layer has 45-9 = <<45-9=36>>36 bricks.
    - The third layer has 36-9 = <<36-9=27>>27 bricks.
    - The three layers have 45+36+27 = <<45+36+27=108>>108 bricks.
    - #### 108
- 第 1 个实例：Gemma stacks toy bricks into a display. The bottom layer has 38 bricks, and each layer has 8 bricks fewer than the layer under it. How many bricks are in the three lowest layers together?（答案 90）

## T192

- 题目：At a hardware shop Bella buys 7 metres of chain at $6 a metre and 4 padlocks at $9 each. A voucher takes $15 off the bill. How much does she pay?
- 解答：
    - The chain costs 7*6 = <<7*6=42>>42 dollars.
    - The padlocks cost 4*9 = <<4*9=36>>36 dollars.
    - After the voucher Bella pays 42+36-15 = <<42+36-15=63>>63 dollars.
    - #### 63
- 第 1 个实例：At a hardware shop Tariq buys 9 metres of chain at $7 a metre and 2 padlocks at $8 each. A voucher takes $5 off the bill. How much does he pay?（答案 74）

## T193

- 题目：Sana takes 3 vitamin tablets every day. One bottle contains 30 tablets. How many bottles does she get through in 90 days?
- 解答：
    - In that time Sana takes 3*90 = <<3*90=270>>270 tablets.
    - That is 270/30 = <<270/30=9>>9 bottles.
    - #### 9
- 第 1 个实例：Aaron takes 4 vitamin tablets every day. One bottle contains 90 tablets. How many bottles does he get through in 180 days?（答案 8）

## T194

- 题目：The machine that Andre looks after wraps 20 chocolate bars a minute, and the bars go into boxes of 30. How many boxes does the machine fill in 4 hours?
- 解答：
    - In an hour the machine wraps 20*60 = <<20*60=1200>>1200 bars.
    - In the given time it wraps 1200*4 = <<1200*4=4800>>4800 bars.
    - They fill 4800/30 = <<4800/30=160>>160 boxes.
    - #### 160
- 第 1 个实例：The machine that Tariq looks after wraps 36 chocolate bars a minute, and the bars go into boxes of 48. How many boxes does the machine fill in 2 hours?（答案 90）

## T195

- 题目：Leon bottles tomato sauce from 5 crates of tomatoes. A crate holds 12 kilograms, and every kilogram of tomatoes gives 3 jars of sauce. How many jars does Leon fill?
- 解答：
    - The crates hold 5*12 = <<5*12=60>>60 kilograms of tomatoes.
    - They give 60*3 = <<60*3=180>>180 jars of sauce.
    - #### 180
- 第 1 个实例：Tessa bottles tomato sauce from 7 crates of tomatoes. A crate holds 8 kilograms, and every kilogram of tomatoes gives 4 jars of sauce. How many jars does Tessa fill?（答案 224）

## T196

- 题目：Nora sorts a coin collection into 4 albums. An album has 12 pages, and a page has 16 pockets for one coin each. When all the coins are in, 10 pockets are still empty. How many coins are in the collection?
- 解答：
    - The albums have 4*12 = <<4*12=48>>48 pages.
    - The pages have 48*16 = <<48*16=768>>768 pockets.
    - The collection has 768-10 = <<768-10=758>>758 coins.
    - #### 758
- 第 1 个实例：Kira sorts a coin collection into 3 albums. An album has 16 pages, and a page has 20 pockets for one coin each. When all the coins are in, 27 pockets are still empty. How many coins are in the collection?（答案 933）

## T197

- 题目：The hair salon that Irene owns does 13 haircuts a day at $22 each. Rent and wages come to $150 a day. How much is left over after 6 days of business?
- 解答：
    - A day of haircuts brings in 13*22 = <<13*22=286>>286 dollars.
    - After rent and wages a day leaves 286-150 = <<286-150=136>>136 dollars.
    - After all the days 136*6 = <<136*6=816>>816 dollars are left over.
    - #### 816
- 第 1 个实例：The hair salon that Clara owns does 23 haircuts a day at $27 each. Rent and wages come to $190 a day. How much is left over after 5 days of business?（答案 2155）

## T198

- 本版改动：措辞。
- 题目：Gemma rides at 21 kilometres per hour and Pedro rides at 16 kilometres per hour in the same direction along the same road. Pedro is 30 kilometres ahead when Gemma sets off. After how many hours does Gemma catch up with Pedro?
- 解答：
    - Every hour Gemma gains 21-16 = <<21-16=5>>5 kilometres on Pedro.
    - Gemma catches up after 30/5 = <<30/5=6>>6 hours.
    - #### 6
- 第 1 个实例：Elena rides at 24 kilometres per hour and Gavin rides at 12 kilometres per hour in the same direction along the same road. Gavin is 36 kilometres ahead when Elena sets off. After how many hours does Elena catch up with Gavin?（答案 3）

## T199

- 题目：A roll of ribbon is 4 metres long. Elias cuts all of it into pieces of 20 centimetres for gift bows and then throws away 5 pieces that have frayed. How many pieces can he use?
- 解答：
    - The roll is 4*100 = <<4*100=400>>400 centimetres long.
    - It gives 400/20 = <<400/20=20>>20 pieces.
    - Elias can use 20-5 = <<20-5=15>>15 pieces.
    - #### 15
- 第 1 个实例：A roll of ribbon is 8 metres long. Hugo cuts all of it into pieces of 50 centimetres for gift bows and then throws away 2 pieces that have frayed. How many pieces can he use?（答案 14）

## T200

- 题目：The plumber Jamal charges $40 for coming out and $25 for every half hour of work. What does a repair cost that keeps him busy for 5 hours?
- 解答：
    - The repair takes 5*2 = <<5*2=10>>10 half hours.
    - The work costs 10*25 = <<10*25=250>>250 dollars.
    - With the charge for coming out the repair costs 40+250 = <<40+250=290>>290 dollars.
    - #### 290
- 第 1 个实例：The plumber Elena charges $30 for coming out and $30 for every half hour of work. What does a repair cost that keeps her busy for 3 hours?（答案 210）

## T201

- 本版改动：题意或数字。
- 题目：The train on which Priya is the guard has 9 carriages with 60 seats each and leaves the depot empty. At the first station 100 passengers get on, and at the second station 90 more get on while nobody gets off. Every passenger takes one seat. How many seats are still free?
- 解答：
    - The train has 9*60 = <<9*60=540>>540 seats.
    - On board are 100+90 = <<100+90=190>>190 passengers.
    - Still free are 540-190 = <<540-190=350>>350 seats.
    - #### 350
- 第 1 个实例：The train on which Arjun is the guard has 5 carriages with 64 seats each and leaves the depot empty. At the first station 90 passengers get on, and at the second station 50 more get on while nobody gets off. Every passenger takes one seat. How many seats are still free?（答案 180）

## T202

- 题目：Elena drives a city bus along a route of 12 kilometres 10 times a day. The bus needs 1 litre of fuel for every 4 kilometres. How many litres of fuel does it need in a day?
- 解答：
    - In a day the bus covers 12*10 = <<12*10=120>>120 kilometres.
    - It needs 120/4 = <<120/4=30>>30 litres of fuel.
    - #### 30
- 第 1 个实例：Dana drives a city bus along a route of 18 kilometres 8 times a day. The bus needs 1 litre of fuel for every 6 kilometres. How many litres of fuel does it need in a day?（答案 24）

## T203

- 题目：With a travel card Olivia earns 700 points for every flight and 150 points for every night in a hotel. This year she takes 6 flights and stays 14 nights in hotels. How many points does she earn this year?
- 解答：
    - The flights earn 700*6 = <<700*6=4200>>4200 points.
    - The hotel nights earn 150*14 = <<150*14=2100>>2100 points.
    - This year Olivia earns 4200+2100 = <<4200+2100=6300>>6300 points.
    - #### 6300
- 第 1 个实例：With a travel card Leon earns 800 points for every flight and 250 points for every night in a hotel. This year he takes 4 flights and stays 12 nights in hotels. How many points does he earn this year?（答案 6200）

## T204

- 本版改动：题意或数字。
- 题目：The lift in the block where Opal lives takes 2 seconds to travel from one floor to the next and waits 11 seconds at every stop in between. How many seconds does it take to go up 8 floors with 4 stops in between?
- 解答：
    - Travelling between the floors takes 2*8 = <<2*8=16>>16 seconds.
    - The stops take 11*4 = <<11*4=44>>44 seconds.
    - The ride takes 16+44 = <<16+44=60>>60 seconds.
    - #### 60
- 第 1 个实例：The lift in the block where Aaron lives takes 3 seconds to travel from one floor to the next and waits 9 seconds at every stop in between. How many seconds does it take to go up 11 floors with 2 stops in between?（答案 51）

## T205

- 本版改动：题意或数字。
- 题目：On the ski lift that Anika operates, a chair for 2 people leaves the bottom station every 12 seconds, and every chair is full. How many people set off on the lift in 10 minutes?
- 解答：
    - The given time is 10*60 = <<10*60=600>>600 seconds.
    - In that time 600/12 = <<600/12=50>>50 chairs leave.
    - They carry 50*2 = <<50*2=100>>100 people.
    - #### 100
- 第 1 个实例：On the ski lift that Leon operates, a chair for 4 people leaves the bottom station every 20 seconds, and every chair is full. How many people set off on the lift in 15 minutes?（答案 180）

## T206

- 本版改动：题意或数字。
- 题目：Stefan takes 23 children ice skating. The rink charges $5 per child to get in and $3 to hire a pair of skates, and 7 of the children bring skates of their own. What does the outing cost for the children?
- 解答：
    - Getting in costs 23*5 = <<23*5=115>>115 dollars.
    - Skates are hired for 23-7 = <<23-7=16>>16 children.
    - Hiring them costs 16*3 = <<16*3=48>>48 dollars.
    - The outing costs 115+48 = <<115+48=163>>163 dollars.
    - #### 163
- 第 1 个实例：Felix takes 24 children ice skating. The rink charges $7 per child to get in and $4 to hire a pair of skates, and 2 of the children bring skates of their own. What does the outing cost for the children?（答案 256）

## T207

- 题目：The climbing wall at the sports centre is 9 metres high. In one session Amara climbs to the top 5 times and climbs back down each time. How many metres does she climb, up and down, in 5 sessions?
- 解答：
    - Going up and coming down once is 9*2 = <<9*2=18>>18 metres.
    - One session comes to 18*5 = <<18*5=90>>90 metres.
    - All the sessions come to 90*5 = <<90*5=450>>450 metres.
    - #### 450
- 第 1 个实例：The climbing wall at the sports centre is 8 metres high. In one session Otto climbs to the top 6 times and climbs back down each time. How many metres does he climb, up and down, in 3 sessions?（答案 288）

## T208

- 题目：Tobias follows a training plan. In week 1 he does 14 push-ups a day, and at the start of every later week the daily number goes up by 4. How many push-ups a day does he do in week 6?
- 解答：
    - By then the number has gone up 6-1 = <<6-1=5>>5 times.
    - It has gone up by 5*4 = <<5*4=20>>20 push-ups.
    - In that week Tobias does 14+20 = <<14+20=34>>34 push-ups a day.
    - #### 34
- 第 1 个实例：Heidi follows a training plan. In week 1 she does 10 push-ups a day, and at the start of every later week the daily number goes up by 2. How many push-ups a day does she do in week 5?（答案 18）

## T209

- 题目：Ethan practises juggling for 15 minutes on each of the 5 school days and for 30 minutes on each of the 2 days of the weekend. How many minutes does he practise in a week?
- 解答：
    - The school days add up to 15*5 = <<15*5=75>>75 minutes.
    - The weekend adds up to 30*2 = <<30*2=60>>60 minutes.
    - In a week Ethan practises for 75+60 = <<75+60=135>>135 minutes.
    - #### 135
- 第 1 个实例：Priya practises juggling for 20 minutes on each of the 5 school days and for 50 minutes on each of the 2 days of the weekend. How many minutes does she practise in a week?（答案 200）

## T210

- 题目：The astronomy club that Sofia leads meets on 5 clear nights a month. On every such night the members draw 5 star charts, and each chart fills 2 pages of the club log. How many pages are filled in 4 months?
- 解答：
    - In a month the members draw 5*5 = <<5*5=25>>25 charts.
    - They fill 25*2 = <<25*2=50>>50 pages a month.
    - Over the months 50*4 = <<50*4=200>>200 pages are filled.
    - #### 200
- 第 1 个实例：The astronomy club that Omar leads meets on 4 clear nights a month. On every such night the members draw 3 star charts, and each chart fills 4 pages of the club log. How many pages are filled in 6 months?（答案 288）

## T211

- 题目：Olivia lets go of a weather balloon. For 14 minutes it rises 280 metres a minute, and for the next 11 minutes it rises 170 metres a minute. How many metres above the ground is it then?
- 解答：
    - In the first part it rises 280*14 = <<280*14=3920>>3920 metres.
    - In the second part it rises 170*11 = <<170*11=1870>>1870 metres.
    - It is then 3920+1870 = <<3920+1870=5790>>5790 metres above the ground.
    - #### 5790
- 第 1 个实例：Leon lets go of a weather balloon. For 8 minutes it rises 340 metres a minute, and for the next 5 minutes it rises 100 metres a minute. How many metres above the ground is it then?（答案 3220）

## T212

- 题目：One battery keeps the drone of Naomi in the air for 30 minutes. She always leaves 2 minutes in reserve, and one pass over the field takes 4 minutes. How many full passes can she fly on one battery?
- 解答：
    - Usable flying time is 30-2 = <<30-2=28>>28 minutes.
    - That is enough for 28/4 = <<28/4=7>>7 passes.
    - #### 7
- 第 1 个实例：One battery keeps the drone of Tessa in the air for 33 minutes. She always leaves 3 minutes in reserve, and one pass over the field takes 5 minutes. How many full passes can she fly on one battery?（答案 6）

## T213

- 本版改动：题意或数字。
- 题目：A robot vacuum cleans 4 square metres of floor a minute. In the flat of Opal it has to clean 5 rooms of 20 square metres each. How many minutes does the robot need for these rooms?
- 解答：
    - The rooms have 5*20 = <<5*20=100>>100 square metres of floor.
    - The robot needs 100/4 = <<100/4=25>>25 minutes.
    - #### 25
- 第 1 个实例：A robot vacuum cleans 2 square metres of floor a minute. In the flat of Mei it has to clean 6 rooms of 12 square metres each. How many minutes does the robot need for these rooms?（答案 36）

## T214

- 题目：Mateo prints 32 chess pieces on a 3D printer. One piece takes 8 grams of filament, and he starts with a new spool of 1000 grams. How many grams of filament are left on the spool?
- 解答：
    - The pieces take 32*8 = <<32*8=256>>256 grams.
    - On the spool 1000-256 = <<1000-256=744>>744 grams are left.
    - #### 744
- 第 1 个实例：Anika prints 21 chess pieces on a 3D printer. One piece takes 11 grams of filament, and she starts with a new spool of 1250 grams. How many grams of filament are left on the spool?（答案 1019）

## T215

- 题目：The web shop that Lena runs has 700 visitors on an ordinary day and 2 times as many on a day with a sale. How many visitors does it have in a week with 6 ordinary days and 1 day with a sale?
- 解答：
    - The ordinary days bring 700*6 = <<700*6=4200>>4200 visitors.
    - The day with the sale brings 700*2 = <<700*2=1400>>1400 visitors.
    - The week brings 4200+1400 = <<4200+1400=5600>>5600 visitors.
    - #### 5600
- 第 1 个实例：The web shop that Caleb runs has 600 visitors on an ordinary day and 3 times as many on a day with a sale. How many visitors does it have in a week with 6 ordinary days and 1 day with a sale?（答案 5400）

## T216

- 题目：In a video game Hannah gets 100 points for every level and 300 points for every boss. She clears 10 levels and defeats 4 bosses, and 200 points are taken away for using hints. What is her final score?
- 解答：
    - The levels give 100*10 = <<100*10=1000>>1000 points.
    - The bosses give 300*4 = <<300*4=1200>>1200 points.
    - The final score is 1000+1200-200 = <<1000+1200-200=2000>>2000 points.
    - #### 2000
- 第 1 个实例：In a video game Otto gets 200 points for every level and 500 points for every boss. He clears 9 levels and defeats 3 bosses, and 150 points are taken away for using hints. What is his final score?（答案 3150）

## T217

- 题目：Pavel makes revision cards for 6 chapters of a chemistry book, 25 cards for each chapter. He manages to write 25 cards in an hour. How many hours does he need for all the cards?
- 解答：
    - Pavel has to write 6*25 = <<6*25=150>>150 cards.
    - That takes 150/25 = <<150/25=6>>6 hours.
    - #### 6
- 第 1 个实例：Mira makes revision cards for 10 chapters of a chemistry book, 15 cards for each chapter. She manages to write 10 cards in an hour. How many hours does she need for all the cards?（答案 15）

## T218

- 题目：Lucy signs up for a Spanish course with 2 classes a week for 8 weeks. A class costs $18, and the course book costs $38. What does the course cost together with the book?
- 解答：
    - The course has 2*8 = <<2*8=16>>16 classes.
    - The classes cost 16*18 = <<16*18=288>>288 dollars.
    - With the book the course costs 288+38 = <<288+38=326>>326 dollars.
    - #### 326
- 第 1 个实例：Freya signs up for a Spanish course with 4 classes a week for 10 weeks. A class costs $15, and the course book costs $30. What does the course cost together with the book?（答案 630）

## T219

- 题目：Leila paints 6 fence panels an hour and Grace paints 4 fence panels an hour. The fence around the playground has 80 panels. How many hours do the two of them need if they work at the same time?
- 解答：
    - Together they paint 6+4 = <<6+4=10>>10 panels an hour.
    - They need 80/10 = <<80/10=8>>8 hours.
    - #### 8
- 第 1 个实例：Priya paints 3 fence panels an hour and Erin paints 2 fence panels an hour. The fence around the playground has 70 panels. How many hours do the two of them need if they work at the same time?（答案 14）

## T220

- 题目：Chloe has saved $100, and Bella has saved $25 more than Chloe. They put their savings together and buy a tent for $130. How much money do they have left?
- 解答：
    - Bella has saved 100+25 = <<100+25=125>>125 dollars.
    - Together they have 100+125 = <<100+125=225>>225 dollars.
    - After buying the tent they have 225-130 = <<225-130=95>>95 dollars left.
    - #### 95
- 第 1 个实例：Ivy has saved $75, and Julia has saved $15 more than Ivy. They put their savings together and buy a tent for $90. How much money do they have left?（答案 75）

## T221

- 题目：Paula picks 18 kilograms of cherries and Quentin picks 14 kilograms. Each of the two keeps 3 kilograms, and they sell the rest for $5 a kilogram. How much money do they get?
- 解答：
    - Together they pick 18+14 = <<18+14=32>>32 kilograms.
    - They keep 3*2 = <<3*2=6>>6 kilograms.
    - They sell 32-6 = <<32-6=26>>26 kilograms.
    - They get 26*5 = <<26*5=130>>130 dollars.
    - #### 130
- 第 1 个实例：Elias picks 19 kilograms of cherries and Clara picks 10 kilograms. Each of the two keeps 4 kilograms, and they sell the rest for $9 a kilogram. How much money do they get?（答案 189）

## T222

- 本版改动：措辞。
- 题目：A candle is 49 centimetres tall when it is new and gets 2 centimetres shorter for every hour that it burns. Julia lets it burn for 4 hours every evening. How tall, in centimetres, is the candle after 2 evenings?
- 解答：
    - In an evening the candle loses 2*4 = <<2*4=8>>8 centimetres.
    - Over the evenings it loses 8*2 = <<8*2=16>>16 centimetres.
    - It is then 49-16 = <<49-16=33>>33 centimetres tall.
    - #### 33
- 第 1 个实例：A candle is 59 centimetres tall when it is new and gets 4 centimetres shorter for every hour that it burns. Farah lets it burn for 3 hours every evening. How tall, in centimetres, is the candle after 3 evenings?（答案 23）

## T223

- 题目：An oak in the park that Hamid tends is 62 years old, and a second oak is 34 years old. The trunk of each has become 3 millimetres thicker in every year of its life. By how many millimetres is the older trunk thicker than the younger one?
- 解答：
    - The older oak has grown for 62-34 = <<62-34=28>>28 years longer.
    - Its trunk is 28*3 = <<28*3=84>>84 millimetres thicker.
    - #### 84
- 第 1 个实例：An oak in the park that Heidi tends is 76 years old, and a second oak is 36 years old. The trunk of each has become 6 millimetres thicker in every year of its life. By how many millimetres is the older trunk thicker than the younger one?（答案 240）

## T224

- 题目：Daniel clears the snow from a car park with 6 rows of 16 spaces. With the snow blower one space takes 4 minutes, and 9 spaces are already done. How many minutes of work are left?
- 解答：
    - The car park has 6*16 = <<6*16=96>>96 spaces.
    - Still to clear are 96-9 = <<96-9=87>>87 spaces.
    - That is 87*4 = <<87*4=348>>348 minutes of work.
    - #### 348
- 第 1 个实例：Finn clears the snow from a car park with 4 rows of 12 spaces. With the snow blower one space takes 2 minutes, and 7 spaces are already done. How many minutes of work are left?（答案 82）

## T225

- 题目：At the sorting office Bella sorts 25 letters a minute. A crate arrives with 400 letters in it. How many minutes does she need to sort 3 crates?
- 解答：
    - The crates hold 400*3 = <<400*3=1200>>1200 letters.
    - Sorting them takes 1200/25 = <<1200/25=48>>48 minutes.
    - #### 48
- 第 1 个实例：At the sorting office Mei sorts 40 letters a minute. A crate arrives with 800 letters in it. How many minutes does she need to sort 5 crates?（答案 100）

## T226

- 题目：The clothes shop where Felix works receives 8 boxes with 30 shirts in each. 12 shirts go into the shop window, and the others are hung on rails that take 12 shirts each. How many rails are filled completely?
- 解答：
    - The boxes hold 8*30 = <<8*30=240>>240 shirts.
    - On rails go 240-12 = <<240-12=228>>228 shirts.
    - They fill 228/12 = <<228/12=19>>19 rails.
    - #### 19
- 第 1 个实例：The clothes shop where Pedro works receives 6 boxes with 20 shirts in each. 8 shirts go into the shop window, and the others are hung on rails that take 16 shirts each. How many rails are filled completely?（答案 7）

## T227

- 题目：In one week Bella sells 9 pairs of running shoes at $120 a pair. As a bonus she receives 10% of the money from these sales. How many dollars is the bonus?
- 解答：
    - The sales come to 9*120 = <<9*120=1080>>1080 dollars.
    - The bonus is 1080*10/100 = <<1080*10/100=108>>108 dollars.
    - #### 108
- 第 1 个实例：In one week Irene sells 8 pairs of running shoes at $60 a pair. As a bonus she receives 15% of the money from these sales. How many dollars is the bonus?（答案 72）

## T228

- 题目：Samir collects toys for a children's ward. Each of 6 school classes hands in 15 toys, and neighbours bring 10 more. The toys are packed 10 to a carton. How many cartons are filled?
- 解答：
    - The classes hand in 15*6 = <<15*6=90>>90 toys.
    - With the neighbours there are 90+10 = <<90+10=100>>100 toys.
    - They fill 100/10 = <<100/10=10>>10 cartons.
    - #### 10
- 第 1 个实例：Jade collects toys for a children's ward. Each of 8 school classes hands in 10 toys, and neighbours bring 28 more. The toys are packed 12 to a carton. How many cartons are filled?（答案 9）

## T229

- 本版改动：题意或数字。
- 题目：The florist Kira puts 8 tulips and 2 lilies into every vase. How many flowers does she need for 14 vases?
- 解答：
    - One vase takes 8+2 = <<8+2=10>>10 flowers.
    - All the vases take 10*14 = <<10*14=140>>140 flowers.
    - #### 140
- 第 1 个实例：The florist Naomi puts 7 tulips and 4 lilies into every vase. How many flowers does she need for 18 vases?（答案 198）

## T230

- 题目：Andre fills party bags for 15 guests. Into every bag go 5 sweets that cost 15 cents each and 4 stickers that cost 25 cents each. How many cents do all the party bags cost?
- 解答：
    - The sweets in one bag cost 5*15 = <<5*15=75>>75 cents.
    - The stickers in one bag cost 4*25 = <<4*25=100>>100 cents.
    - One bag costs 75+100 = <<75+100=175>>175 cents.
    - All the bags cost 175*15 = <<175*15=2625>>2625 cents.
    - #### 2625
- 第 1 个实例：Naomi fills party bags for 11 guests. Into every bag go 4 sweets that cost 10 cents each and 5 stickers that cost 40 cents each. How many cents do all the party bags cost?（答案 2640）

## T231

- 本版改动：题意或数字。
- 题目：For a barbecue Pavel buys 9 packs of sausages with 10 sausages in a pack. At the barbecue 13 people eat 4 sausages each, and nobody else eats any. How many sausages are left at the end?
- 解答：
    - Pavel buys 9*10 = <<9*10=90>>90 sausages.
    - The people eat 13*4 = <<13*4=52>>52 sausages.
    - At the end 90-52 = <<90-52=38>>38 sausages are left.
    - #### 38
- 第 1 个实例：For a barbecue Daniel buys 7 packs of sausages with 6 sausages in a pack. At the barbecue 9 people eat 2 sausages each, and nobody else eats any. How many sausages are left at the end?（答案 24）

## T232

- 本版改动：题意或数字。
- 题目：A walking party of 16 people, Gemma among them, sets out on a mountain walk. Each walker should drink 250 millilitres of water an hour, and the walk lasts 5 hours. How many litres of water does the party need?
- 解答：
    - In an hour the party drinks 16*250 = <<16*250=4000>>4000 millilitres.
    - For the whole walk it needs 4000*5 = <<4000*5=20000>>20000 millilitres.
    - That is 20000/1000 = <<20000/1000=20>>20 litres.
    - #### 20
- 第 1 个实例：A walking party of 8 people, Pedro among them, sets out on a mountain walk. Each walker should drink 500 millilitres of water an hour, and the walk lasts 4 hours. How many litres of water does the party need?（答案 16）

## T233

- 题目：The sailing school that Tobias runs has 5 dinghies, and every dinghy takes 3 learners on a course. A learner pays $90 for a course. How much does the school take in over a summer with 5 fully booked courses?
- 解答：
    - One course has 5*3 = <<5*3=15>>15 learners.
    - One course brings in 15*90 = <<15*90=1350>>1350 dollars.
    - The summer brings in 1350*5 = <<1350*5=6750>>6750 dollars.
    - #### 6750
- 第 1 个实例：The sailing school that Elias runs has 4 dinghies, and every dinghy takes 2 learners on a course. A learner pays $110 for a course. How much does the school take in over a summer with 3 fully booked courses?（答案 2640）

## T234

- 题目：To check the lamp, the keeper Aaron goes up the 160 steps of a lighthouse 2 times a day. How many steps does he go up in 9 days?
- 解答：
    - In a day Aaron goes up 160*2 = <<160*2=320>>320 steps.
    - In all the days that is 320*9 = <<320*9=2880>>2880 steps.
    - #### 2880
- 第 1 个实例：To check the lamp, the keeper Grace goes up the 200 steps of a lighthouse 4 times a day. How many steps does she go up in 8 days?（答案 6400）

## T235

- 题目：At the zoo Hannah feeds 12 penguins 2 times a day. At every feeding each penguin gets 3 herrings. How many herrings does Hannah hand out in 3 days?
- 解答：
    - One feeding takes 12*3 = <<12*3=36>>36 herrings.
    - One day takes 36*2 = <<36*2=72>>72 herrings.
    - All the days take 72*3 = <<72*3=216>>216 herrings.
    - #### 216
- 第 1 个实例：At the zoo Elena feeds 30 penguins 2 times a day. At every feeding each penguin gets 5 herrings. How many herrings does Elena hand out in 4 days?（答案 1200）

## T236

- 题目：Oscar grows mushrooms on 11 racks, and each rack gives 6 kilograms a week. A restaurant takes 16 kilograms every week, and the rest is sold at a market for $7 a kilogram. How much does the market bring in each week?
- 解答：
    - In a week the racks give 11*6 = <<11*6=66>>66 kilograms.
    - For the market 66-16 = <<66-16=50>>50 kilograms remain.
    - The market brings in 50*7 = <<50*7=350>>350 dollars.
    - #### 350
- 第 1 个实例：Leila grows mushrooms on 8 racks, and each rack gives 5 kilograms a week. A restaurant takes 11 kilograms every week, and the rest is sold at a market for $8 a kilogram. How much does the market bring in each week?（答案 232）

## T237

- 题目：Andre harvests 40 olive trees and gets 12 kilograms of olives from every tree. It takes 6 kilograms of olives to press 1 litre of oil. How many litres of oil does the harvest give?
- 解答：
    - The harvest is 40*12 = <<40*12=480>>480 kilograms of olives.
    - It gives 480/6 = <<480/6=80>>80 litres of oil.
    - #### 80
- 第 1 个实例：Ravi harvests 35 olive trees and gets 24 kilograms of olives from every tree. It takes 5 kilograms of olives to press 1 litre of oil. How many litres of oil does the harvest give?（答案 168）

## T238

- 题目：The greenhouse of Naomi is heated for 5 hours every night, and the heater burns 4 litres of oil an hour. The oil tank holds 360 litres. For how many nights does a full tank last?
- 解答：
    - In a night the heater burns 5*4 = <<5*4=20>>20 litres.
    - A full tank lasts 360/20 = <<360/20=18>>18 nights.
    - #### 18
- 第 1 个实例：The greenhouse of Leon is heated for 8 hours every night, and the heater burns 3 litres of oil an hour. The oil tank holds 240 litres. For how many nights does a full tank last?（答案 10）

## T239

- 题目：Rafael puts 300 young trout into each of 4 ponds. By autumn herons have taken 37 fish from every pond. How many trout are left in the ponds altogether?
- 解答：
    - In each pond 300-37 = <<300-37=263>>263 trout are left.
    - Altogether 263*4 = <<263*4=1052>>1052 trout are left.
    - #### 1052
- 第 1 个实例：Bruno puts 275 young trout into each of 3 ponds. By autumn herons have taken 14 fish from every pond. How many trout are left in the ponds altogether?（答案 783）

## T240

- 题目：Amara cooks for a lunch with 35 guests, and every guest is to get 4 spring rolls. The fryer takes 20 rolls at a time, and one load needs 8 minutes. How many minutes of frying is that?
- 解答：
    - Amara needs 35*4 = <<35*4=140>>140 spring rolls.
    - That is 140/20 = <<140/20=7>>7 loads.
    - Frying them takes 7*8 = <<7*8=56>>56 minutes.
    - #### 56
- 第 1 个实例：Nora cooks for a lunch with 40 guests, and every guest is to get 3 spring rolls. The fryer takes 10 rolls at a time, and one load needs 6 minutes. How many minutes of frying is that?（答案 72）

## T241

- 题目：From a food truck Samir sells 45 burritos at midday and 55 in the evening. A burrito is sold for $9 and costs $3 to make. How much profit does the day bring?
- 解答：
    - In the day Samir sells 45+55 = <<45+55=100>>100 burritos.
    - Each one brings a profit of 9-3 = <<9-3=6>>6 dollars.
    - The profit of the day is 100*6 = <<100*6=600>>600 dollars.
    - #### 600
- 第 1 个实例：From a food truck Malik sells 50 burritos at midday and 60 in the evening. A burrito is sold for $12 and costs $4 to make. How much profit does the day bring?（答案 880）

## T242

- 题目：Tobias restocks 6 drinks machines. A machine has 8 shelves that take 9 cans each, and in every machine 14 cans are still there when he arrives. How many cans does he put in to fill all the machines?
- 解答：
    - A full machine holds 8*9 = <<8*9=72>>72 cans.
    - Each machine needs 72-14 = <<72-14=58>>58 new cans.
    - For all the machines Tobias puts in 58*6 = <<58*6=348>>348 cans.
    - #### 348
- 第 1 个实例：Nina restocks 8 drinks machines. A machine has 7 shelves that take 11 cans each, and in every machine 12 cans are still there when she arrives. How many cans does she put in to fill all the machines?（答案 520）

## T243

- 题目：The laundrette that Samir owns has 8 washing machines. On an average day each machine runs 4 times, and a wash costs $3. Water and electricity cost $45 a day. How much is left from an average day?
- 解答：
    - On an average day there are 8*4 = <<8*4=32>>32 washes.
    - They bring in 32*3 = <<32*3=96>>96 dollars.
    - After water and electricity 96-45 = <<96-45=51>>51 dollars are left.
    - #### 51
- 第 1 个实例：The laundrette that Dario owns has 9 washing machines. On an average day each machine runs 9 times, and a wash costs $4. Water and electricity cost $50 a day. How much is left from an average day?（答案 274）

## T244

- 题目：As a guide Kira leads kayak tours that are 16 kilometres long. She leads 6 tours a week for the 17 weeks of the season. How many kilometres does she paddle in a season?
- 解答：
    - In a week Kira paddles 16*6 = <<16*6=96>>96 kilometres.
    - In a season she paddles 96*17 = <<96*17=1632>>1632 kilometres.
    - #### 1632
- 第 1 个实例：As a guide Otto leads kayak tours that are 8 kilometres long. He leads 3 tours a week for the 13 weeks of the season. How many kilometres does he paddle in a season?（答案 312）

## T245

- 题目：Erin hires scaffolding for a house. The firm charges $40 for every day, weekends included, and $90 once for delivery. The scaffolding stays up for 5 full weeks. What is the bill?
- 解答：
    - The scaffolding stays up for 5*7 = <<5*7=35>>35 days.
    - The days cost 35*40 = <<35*40=1400>>1400 dollars.
    - With delivery the bill is 1400+90 = <<1400+90=1490>>1490 dollars.
    - #### 1490
- 第 1 个实例：Nikhil hires scaffolding for a house. The firm charges $25 for every day, weekends included, and $120 once for delivery. The scaffolding stays up for 4 full weeks. What is the bill?（答案 820）

## T246

- 题目：Ivy re-covers a roof of 120 square metres. One bundle of shingles is enough for 4 square metres and costs $37. What do the shingles for the roof cost?
- 解答：
    - The roof takes 120/4 = <<120/4=30>>30 bundles.
    - The shingles cost 30*37 = <<30*37=1110>>1110 dollars.
    - #### 1110
- 第 1 个实例：Kofi re-covers a roof of 60 square metres. One bundle of shingles is enough for 3 square metres and costs $29. What do the shingles for the roof cost?（答案 580）

## T247

- 题目：For a garden path Farah mixes 30 barrow loads of concrete. A load takes 3 shovels of cement, and one bag of cement is good for 10 shovels. How many bags of cement does the path use?
- 解答：
    - The loads take 30*3 = <<30*3=90>>90 shovels of cement.
    - That is 90/10 = <<90/10=9>>9 bags.
    - #### 9
- 第 1 个实例：For a garden path Tessa mixes 24 barrow loads of concrete. A load takes 2 shovels of cement, and one bag of cement is good for 6 shovels. How many bags of cement does the path use?（答案 8）

## T248

- 题目：Kenji hangs wallpaper in 4 bedrooms. A bedroom takes 6 rolls of wallpaper at $19 a roll and 3 tubs of paste at $8 a tub. What do the materials for all the bedrooms cost?
- 解答：
    - The wallpaper for one bedroom costs 6*19 = <<6*19=114>>114 dollars.
    - The paste for one bedroom costs 3*8 = <<3*8=24>>24 dollars.
    - One bedroom costs 114+24 = <<114+24=138>>138 dollars.
    - All the bedrooms cost 138*4 = <<138*4=552>>552 dollars.
    - #### 552
- 第 1 个实例：Felix hangs wallpaper in 2 bedrooms. A bedroom takes 7 rolls of wallpaper at $13 a roll and 2 tubs of paste at $7 a tub. What do the materials for all the bedrooms cost?（答案 210）

## T249

- 题目：A wooden deck is made of 144 boards. Caleb cuts and fixes 4 boards an hour and works on the deck for 4 hours a day. After how many days is the deck finished?
- 解答：
    - In a day Caleb fixes 4*4 = <<4*4=16>>16 boards.
    - The deck is finished after 144/16 = <<144/16=9>>9 days.
    - #### 9
- 第 1 个实例：A wooden deck is made of 240 boards. Bruno cuts and fixes 8 boards an hour and works on the deck for 6 hours a day. After how many days is the deck finished?（答案 5）

## T250

- 本版改动：题意或数字。
- 题目：Erin binds notebooks by hand. A notebook is sewn from 17 folded sheets, and every folded sheet makes 4 pages. How many pages are there in an order of 11 notebooks?
- 解答：
    - One notebook has 17*4 = <<17*4=68>>68 pages.
    - The order has 68*11 = <<68*11=748>>748 pages.
    - #### 748
- 第 1 个实例：Amara binds notebooks by hand. A notebook is sewn from 22 folded sheets, and every folded sheet makes 8 pages. How many pages are there in an order of 14 notebooks?（答案 2464）

## T251

- 题目：The press that Irene operates prints 200 newspapers a minute. The morning edition has 11000 copies and the evening edition has 4000 copies. For how many minutes does the press run to print both editions?
- 解答：
    - Both editions together have 11000+4000 = <<11000+4000=15000>>15000 copies.
    - The press runs for 15000/200 = <<15000/200=75>>75 minutes.
    - #### 75
- 第 1 个实例：The press that Rosa operates prints 400 newspapers a minute. The morning edition has 13000 copies and the evening edition has 5000 copies. For how many minutes does the press run to print both editions?（答案 45）

## T252

- 题目：Elias letters wedding invitations by hand. One invitation takes 20 minutes, and he sits at the desk for 3 hours a day. How many invitations does he finish in 3 days?
- 解答：
    - A day at the desk is 3*60 = <<3*60=180>>180 minutes.
    - In a day Elias finishes 180/20 = <<180/20=9>>9 invitations.
    - In all the days he finishes 9*3 = <<9*3=27>>27 invitations.
    - #### 27
- 第 1 个实例：Dana letters wedding invitations by hand. One invitation takes 15 minutes, and she sits at the desk for 4 hours a day. How many invitations does she finish in 2 days?（答案 32）

## T253

- 题目：Gavin knits a blanket out of 8 strips with 5 squares in each strip. A square uses up 20 metres of wool, and a ball of wool is 200 metres long. How many balls of wool go into the blanket?
- 解答：
    - The blanket has 8*5 = <<8*5=40>>40 squares.
    - They use up 40*20 = <<40*20=800>>800 metres of wool.
    - That is 800/200 = <<800/200=4>>4 balls.
    - #### 4
- 第 1 个实例：Hugo knits a blanket out of 10 strips with 6 squares in each strip. A square uses up 15 metres of wool, and a ball of wool is 150 metres long. How many balls of wool go into the blanket?（答案 6）

## T254

- 题目：Amara makes soap in a mould that turns out 10 bars at a time. She fills the mould 6 times, keeps 4 bars for the family and sells the others in pairs at $6 a pair. How much money do the pairs bring in?
- 解答：
    - The mould turns out 10*6 = <<10*6=60>>60 bars.
    - For sale there are 60-4 = <<60-4=56>>56 bars.
    - They make 56/2 = <<56/2=28>>28 pairs.
    - The pairs bring in 28*6 = <<28*6=168>>168 dollars.
    - #### 168
- 第 1 个实例：Erin makes soap in a mould that turns out 8 bars at a time. She fills the mould 5 times, keeps 6 bars for the family and sells the others in pairs at $9 a pair. How much money do the pairs bring in?（答案 153）

## T255

- 题目：Fatima carves 11 wooden spoons a day and sells them at a craft market in sets of 4 for $20 a set. How much do 8 days of carving bring in if every set is sold?
- 解答：
    - In that time Fatima carves 11*8 = <<11*8=88>>88 spoons.
    - They make 88/4 = <<88/4=22>>22 sets.
    - The sets bring in 22*20 = <<22*20=440>>440 dollars.
    - #### 440
- 第 1 个实例：Ethan carves 6 wooden spoons a day and sells them at a craft market in sets of 6 for $18 a set. How much do 4 days of carving bring in if every set is sold?（答案 72）

## T256

- 题目：Clara builds picture frames. A frame has 2 long sides of 65 centimetres and 2 short sides of 30 centimetres, all cut from the same moulding. How many centimetres of moulding go into 3 frames?
- 解答：
    - The long sides take 65*2 = <<65*2=130>>130 centimetres.
    - The short sides take 30*2 = <<30*2=60>>60 centimetres.
    - One frame takes 130+60 = <<130+60=190>>190 centimetres.
    - All the frames take 190*3 = <<190*3=570>>570 centimetres.
    - #### 570
- 第 1 个实例：Marco builds picture frames. A frame has 2 long sides of 50 centimetres and 2 short sides of 20 centimetres, all cut from the same moulding. How many centimetres of moulding go into 7 frames?（答案 980）

## T257

- 题目：The tailor Heidi needs 20 minutes to shorten a pair of trousers and 30 minutes to put in a new zip. Today she has 5 pairs of trousers to shorten and 5 zips to put in. How many of the 480 minutes of her working day are left for other jobs?
- 解答：
    - The trousers take 20*5 = <<20*5=100>>100 minutes.
    - The zips take 30*5 = <<30*5=150>>150 minutes.
    - For other jobs 480-100-150 = <<480-100-150=230>>230 minutes are left.
    - #### 230
- 第 1 个实例：The tailor Pedro needs 25 minutes to shorten a pair of trousers and 20 minutes to put in a new zip. Today he has 4 pairs of trousers to shorten and 3 zips to put in. How many of the 480 minutes of his working day are left for other jobs?（答案 320）

## T258

- 题目：The locksmith Jamal can cut 20 keys an hour. A school orders 3 keys for each of its 60 doors. How many hours does Jamal need for the order?
- 解答：
    - The order is for 3*60 = <<3*60=180>>180 keys.
    - It takes 180/20 = <<180/20=9>>9 hours.
    - #### 9
- 第 1 个实例：The locksmith Chloe can cut 30 keys an hour. A school orders 5 keys for each of its 120 doors. How many hours does Chloe need for the order?（答案 20）

## T259

- 本版改动：加条件。
- 题目：Pavel tunes pianos in people's homes. One tuning takes 100 minutes, and every drive takes 35 minutes. How many minutes does a day with 3 tunings and 2 drives take?
- 解答：
    - The tunings take 100*3 = <<100*3=300>>300 minutes.
    - The drives take 35*2 = <<35*2=70>>70 minutes.
    - The day takes 300+70 = <<300+70=370>>370 minutes.
    - #### 370
- 第 1 个实例：Karl tunes pianos in people's homes. One tuning takes 80 minutes, and every drive takes 40 minutes. How many minutes does a day with 5 tunings and 3 drives take?（答案 520）

## T260

- 题目：Sana presents a radio programme that lasts 120 minutes. It has 11 songs of 5 minutes each and 11 minutes of news, and the rest of the time is talk. How many minutes of talk are there?
- 解答：
    - The songs last 11*5 = <<11*5=55>>55 minutes.
    - Songs and news together last 55+11 = <<55+11=66>>66 minutes.
    - For talk there are 120-66 = <<120-66=54>>54 minutes.
    - #### 54
- 第 1 个实例：Bruno presents a radio programme that lasts 90 minutes. It has 9 songs of 3 minutes each and 14 minutes of news, and the rest of the time is talk. How many minutes of talk are there?（答案 49）

## T261

- 题目：Nina assembles 10 circuit boards an hour and Farah assembles 7 circuit boards an hour. In a shift of 8 hours Nina works the whole time, while Farah is away for 1 hour. How many boards do the two of them assemble in the shift?
- 解答：
    - Nina assembles 10*8 = <<10*8=80>>80 boards.
    - Farah works for 8-1 = <<8-1=7>>7 hours.
    - Farah assembles 7*7 = <<7*7=49>>49 boards.
    - Together they assemble 80+49 = <<80+49=129>>129 boards.
    - #### 129
- 第 1 个实例：Chloe assembles 6 circuit boards an hour and Pavel assembles 9 circuit boards an hour. In a shift of 7 hours Chloe works the whole time, while Pavel is away for 1 hour. How many boards do the two of them assemble in the shift?（答案 96）

## T262

- 题目：Hamid and Lucas take turns at the wheel on a journey of 750 kilometres. First Hamid drives 150 kilometres, then Lucas drives 150 kilometres. How many kilometres are still to go?
- 解答：
    - So far they have driven 150+150 = <<150+150=300>>300 kilometres.
    - Still to go are 750-300 = <<750-300=450>>450 kilometres.
    - #### 450
- 第 1 个实例：Julia and Elias take turns at the wheel on a journey of 900 kilometres. First Julia drives 230 kilometres, then Elias drives 250 kilometres. How many kilometres are still to go?（答案 420）

## T263

- 题目：In the vote for class representative Kira gets 12 votes and Felix gets 6 votes fewer than Kira. They are the only candidates, and 3 pupils do not vote at all. How many pupils are in the class?
- 解答：
    - Felix gets 12-6 = <<12-6=6>>6 votes.
    - The class has 12+6+3 = <<12+6+3=21>>21 pupils.
    - #### 21
- 第 1 个实例：In the vote for class representative Sana gets 17 votes and Leila gets 3 votes fewer than Sana. They are the only candidates, and 5 pupils do not vote at all. How many pupils are in the class?（答案 36）

## T264

- 题目：Quentin reads 31 pages an hour and Rosa reads 19 pages an hour. Both of them read for 4 hours every evening. How many pages have they read between them after 6 evenings?
- 解答：
    - In an hour the two read 31+19 = <<31+19=50>>50 pages.
    - In an evening they read 50*4 = <<50*4=200>>200 pages.
    - After the evenings they have read 200*6 = <<200*6=1200>>1200 pages.
    - #### 1200
- 第 1 个实例：Gavin reads 27 pages an hour and Heidi reads 29 pages an hour. Both of them read for 2 hours every evening. How many pages have they read between them after 4 evenings?（答案 448）

## T265

- 题目：Bruno wins $900 in a baking contest. He gives $40 to each of 4 friends who helped and puts half of the remaining money into a savings account. How much goes into the savings account?
- 解答：
    - The friends get 40*4 = <<40*4=160>>160 dollars.
    - That leaves 900-160 = <<900-160=740>>740 dollars.
    - Into the savings account go 740/2 = <<740/2=370>>370 dollars.
    - #### 370
- 第 1 个实例：Hamid wins $700 in a baking contest. He gives $50 to each of 5 friends who helped and puts half of the remaining money into a savings account. How much goes into the savings account?（答案 225）

## T266

- 题目：At sunrise the thermometer at the weather hut of Arjun reads 9 degrees. The temperature climbs 3 degrees an hour for 5 hours and has dropped 7 degrees from that peak by the evening. What does the thermometer read in the evening?
- 解答：
    - During the morning the temperature climbs 3*5 = <<3*5=15>>15 degrees.
    - In the evening the thermometer reads 9+15-7 = <<9+15-7=17>>17 degrees.
    - #### 17
- 第 1 个实例：At sunrise the thermometer at the weather hut of Kofi reads 11 degrees. The temperature climbs 2 degrees an hour for 4 hours and has dropped 4 degrees from that peak by the evening. What does the thermometer read in the evening?（答案 15）

## T267

- 本版改动：措辞。
- 题目：Nora starts at the surface of the sea and dives down 7 metres a minute for 3 minutes. Then she comes up 9 metres to look at a reef. How many metres below the surface is the reef?
- 解答：
    - Nora goes down 7*3 = <<7*3=21>>21 metres.
    - The reef is 21-9 = <<21-9=12>>12 metres below the surface.
    - #### 12
- 第 1 个实例：Olivia starts at the surface of the sea and dives down 4 metres a minute for 4 minutes. Then she comes up 3 metres to look at a reef. How many metres below the surface is the reef?（答案 13）

## T268

- 题目：The water butt behind the shed of Oscar holds 200 litres and is three quarters full. Oscar takes out 5 watering cans of 11 litres each. How many litres are left in the butt?
- 解答：
    - The butt contains 200*3/4 = <<200*3/4=150>>150 litres.
    - The watering cans take 5*11 = <<5*11=55>>55 litres.
    - In the butt 150-55 = <<150-55=95>>95 litres are left.
    - #### 95
- 第 1 个实例：The water butt behind the shed of Hugo holds 240 litres and is three quarters full. Hugo takes out 6 watering cans of 8 litres each. How many litres are left in the butt?（答案 132）

## T269

- 题目：A boat trip around the harbour costs $18 for an adult, and a child pays half of that. Elias buys tickets for 4 adults and 2 children. What do the tickets cost?
- 解答：
    - A ticket for a child costs 18/2 = <<18/2=9>>9 dollars.
    - The adults pay 18*4 = <<18*4=72>>72 dollars.
    - The children pay 9*2 = <<9*2=18>>18 dollars.
    - The tickets cost 72+18 = <<72+18=90>>90 dollars.
    - #### 90
- 第 1 个实例：A boat trip around the harbour costs $16 for an adult, and a child pays half of that. Felix buys tickets for 2 adults and 5 children. What do the tickets cost?（答案 72）

## T270

- 题目：Opal buys a laptop that costs $1020. She pays $300 straight away and the rest in 10 equal monthly instalments. How many dollars is one instalment?
- 解答：
    - After the first payment 1020-300 = <<1020-300=720>>720 dollars remain.
    - One instalment is 720/10 = <<720/10=72>>72 dollars.
    - #### 72
- 第 1 个实例：Hamid buys a laptop that costs $1140. He pays $180 straight away and the rest in 6 equal monthly instalments. How many dollars is one instalment?（答案 160）

## T271

- 题目：Before a trip abroad Rafael changes $150 into crowns and gets 7 crowns for every dollar. During the trip he spends 210 crowns. How many crowns does he bring back?
- 解答：
    - Rafael gets 150*7 = <<150*7=1050>>1050 crowns.
    - He brings back 1050-210 = <<1050-210=840>>840 crowns.
    - #### 840
- 第 1 个实例：Before a trip abroad Arjun changes $190 into crowns and gets 6 crowns for every dollar. During the trip he spends 150 crowns. How many crowns does he bring back?（答案 990）

## T272

- 题目：The tram ride from the flat of Daniel to the office takes 15 minutes each way. He goes there and back on 20 days a month. How many hours a month does he spend on the tram?
- 解答：
    - Going there and back takes 15*2 = <<15*2=30>>30 minutes.
    - In a month that is 30*20 = <<30*20=600>>600 minutes.
    - In hours it is 600/60 = <<600/60=10>>10.
    - #### 10
- 第 1 个实例：The tram ride from the flat of Opal to the office takes 45 minutes each way. She goes there and back on 18 days a month. How many hours a month does she spend on the tram?（答案 27）

## T273

- 题目：Dana mixes a shade of green from 4 parts of blue paint and 3 parts of yellow paint. One part is 250 millilitres. How many millilitres of green paint does she get?
- 解答：
    - The mixture has 4+3 = <<4+3=7>>7 parts.
    - That makes 7*250 = <<7*250=1750>>1750 millilitres of green paint.
    - #### 1750
- 第 1 个实例：Freya mixes a shade of green from 5 parts of blue paint and 7 parts of yellow paint. One part is 150 millilitres. How many millilitres of green paint does she get?（答案 1800）

## T274

- 题目：Elias builds a model of a cargo ship at a scale of 1 to 50. The real ship is 60 metres long. How many centimetres long is the model?
- 解答：
    - The real ship is 60*100 = <<60*100=6000>>6000 centimetres long.
    - The model is 6000/50 = <<6000/50=120>>120 centimetres long.
    - #### 120
- 第 1 个实例：Bruno builds a model of a cargo ship at a scale of 1 to 200. The real ship is 120 metres long. How many centimetres long is the model?（答案 60）

## T275

- 题目：On the map that Irene carries, 1 centimetre stands for 5 kilometres. The way to the coast measures 12 centimetres on the map, and the way home along the river measures 18 centimetres. How many kilometres is the whole outing?
- 解答：
    - On the map the outing measures 12+18 = <<12+18=30>>30 centimetres.
    - In reality it is 30*5 = <<30*5=150>>150 kilometres.
    - #### 150
- 第 1 个实例：On the map that Aisha carries, 1 centimetre stands for 4 kilometres. The way to the coast measures 6 centimetres on the map, and the way home along the river measures 13 centimetres. How many kilometres is the whole outing?（答案 76）

## T276

- 本版改动：措辞。
- 题目：A recipe for a sponge cake is enough for 6 people and takes 2 eggs. Oscar bakes for a party of 24 people. How many eggs does he need?
- 解答：
    - The recipe has to be made 24/6 = <<24/6=4>>4 times over.
    - Oscar needs 4*2 = <<4*2=8>>8 eggs.
    - #### 8
- 第 1 个实例：A recipe for a sponge cake is enough for 2 people and takes 5 eggs. Paula bakes for a party of 36 people. How many eggs does she need?（答案 90）

## T277

- 题目：At a pancake stand Bruno gets 20 pancakes out of one jug of batter. He mixes 6 jugs and sells the pancakes in portions of 3. How many portions can he sell?
- 解答：
    - The batter gives 20*6 = <<20*6=120>>120 pancakes.
    - They make 120/3 = <<120/3=40>>40 portions.
    - #### 40
- 第 1 个实例：At a pancake stand Jamal gets 12 pancakes out of one jug of batter. He mixes 4 jugs and sells the pancakes in portions of 2. How many portions can he sell?（答案 24）

## T278

- 本版改动：题意或数字。
- 题目：The swimming pool where Farah is head lifeguard is open for 10 hours a day on 7 days a week. While it is open, 3 lifeguards must be on duty. How many hours do the lifeguards work between them in a week?
- 解答：
    - One day takes 10*3 = <<10*3=30>>30 hours of work.
    - A week takes 30*7 = <<30*7=210>>210 hours of work.
    - #### 210
- 第 1 个实例：The swimming pool where Felix is head lifeguard is open for 11 hours a day on 6 days a week. While it is open, 4 lifeguards must be on duty. How many hours do the lifeguards work between them in a week?（答案 264）

## T279

- 本版改动：题意或数字。
- 题目：During a night shift of 12 hours, the nurse Clara makes one round of the ward every 3 hours, the first one 3 hours into the shift, and checks each of 13 patients on every round. How many patient checks does Clara make during the shift?
- 解答：
    - The shift has 12/3 = <<12/3=4>>4 rounds.
    - In all Clara makes 4*13 = <<4*13=52>>52 patient checks.
    - #### 52
- 第 1 个实例：During a night shift of 8 hours, the nurse Oscar makes one round of the ward every 4 hours, the first one 4 hours into the shift, and checks each of 10 patients on every round. How many patient checks does Oscar make during the shift?（答案 20）

## T280

- 题目：A fire engine carries 12 lengths of hose, each 15 metres long. To reach a burning barn, the crew of Jamal joins 9 lengths together. How many metres of hose stay on the engine?
- 解答：
    - On the engine 12-9 = <<12-9=3>>3 lengths stay.
    - That is 3*15 = <<3*15=45>>45 metres of hose.
    - #### 45
- 第 1 个实例：A fire engine carries 20 lengths of hose, each 20 metres long. To reach a burning barn, the crew of Zara joins 5 lengths together. How many metres of hose stay on the engine?（答案 300）

## T281

- 题目：At the post office Aaron buys 5 sheets of stamps. A sheet has 6 rows of 8 stamps. He sticks 23 of the stamps on invitations. How many stamps does he have left?
- 解答：
    - One sheet has 6*8 = <<6*8=48>>48 stamps.
    - The sheets have 48*5 = <<48*5=240>>240 stamps.
    - Aaron has 240-23 = <<240-23=217>>217 stamps left.
    - #### 217
- 第 1 个实例：At the post office Leon buys 2 sheets of stamps. A sheet has 4 rows of 10 stamps. He sticks 24 of the stamps on invitations. How many stamps does he have left?（答案 56）

## T282

- 题目：Lucy takes 8 rolls of coins to the bank. Every roll holds 80 coins of 25 cents. How many dollars are the rolls worth?
- 解答：
    - The rolls hold 8*80 = <<8*80=640>>640 coins.
    - The coins are worth 640*25 = <<640*25=16000>>16000 cents.
    - In dollars that is 16000/100 = <<16000/100=160>>160.
    - #### 160
- 第 1 个实例：Dario takes 7 rolls of coins to the bank. Every roll holds 20 coins of 25 cents. How many dollars are the rolls worth?（答案 35）

## T283

- 题目：At a charity shop Olivia sorts 6 bags of donated clothes with 20 pieces in each bag. One piece in every 4 is too worn to be sold. How many pieces can go on sale?
- 解答：
    - The bags hold 6*20 = <<6*20=120>>120 pieces.
    - Too worn are 120/4 = <<120/4=30>>30 pieces.
    - On sale go 120-30 = <<120-30=90>>90 pieces.
    - #### 90
- 第 1 个实例：At a charity shop Liam sorts 12 bags of donated clothes with 30 pieces in each bag. One piece in every 10 is too worn to be sold. How many pieces can go on sale?（答案 324）

## T284

- 本版改动：措辞。
- 题目：Arjun gives a pottery class for 20 learners. Every learner is given 750 grams of clay, and the clay is bought in blocks of 5 kilograms. How many blocks does the class use?
- 解答：
    - The class uses 20*750 = <<20*750=15000>>15000 grams of clay.
    - One block weighs 5*1000 = <<5*1000=5000>>5000 grams.
    - The class uses 15000/5000 = <<15000/5000=3>>3 blocks.
    - #### 3
- 第 1 个实例：Paula gives a pottery class for 8 learners. Every learner is given 1000 grams of clay, and the clay is bought in blocks of 2 kilograms. How many blocks does the class use?（答案 4）

## T285

- 题目：The stage crew that Hannah leads changes the set 3 times in every performance of a play, and one change takes 10 minutes. How many hours does the crew spend changing the set over 20 performances?
- 解答：
    - One performance has 3*10 = <<3*10=30>>30 minutes of set changes.
    - All the performances have 30*20 = <<30*20=600>>600 minutes.
    - That is 600/60 = <<600/60=10>>10 hours.
    - #### 10
- 第 1 个实例：The stage crew that Daniel leads changes the set 5 times in every performance of a play, and one change takes 4 minutes. How many hours does the crew spend changing the set over 12 performances?（答案 4）

## T286

- 题目：Andre teaches 4 dance groups with 17 dancers in each group. For the summer show every dancer wears 2 metres of ribbon. How many metres of ribbon does Andre order?
- 解答：
    - The groups have 4*17 = <<4*17=68>>68 dancers.
    - Andre orders 68*2 = <<68*2=136>>136 metres of ribbon.
    - #### 136
- 第 1 个实例：Nina teaches 3 dance groups with 18 dancers in each group. For the summer show every dancer wears 3 metres of ribbon. How many metres of ribbon does Nina order?（答案 162）

## T287

- 题目：A film runs for 120 minutes. The cinema where Liam is the projectionist shows it 5 times in a row, with 20 minutes of cleaning after every showing. How many minutes pass from the first start to the end of the last cleaning?
- 解答：
    - One showing with its cleaning takes 120+20 = <<120+20=140>>140 minutes.
    - All the showings take 140*5 = <<140*5=700>>700 minutes.
    - #### 700
- 第 1 个实例：A film runs for 135 minutes. The cinema where Ivan is the projectionist shows it 4 times in a row, with 15 minutes of cleaning after every showing. How many minutes pass from the first start to the end of the last cleaning?（答案 600）

## T288

- 题目：Karl takes the yearly pictures at a school. For one class of 28 pupils he needs 2 minutes for the portrait of each pupil and 11 minutes for the picture of the whole class. How many minutes does one class take?
- 解答：
    - The portraits take 28*2 = <<28*2=56>>56 minutes.
    - With the class picture one class takes 56+11 = <<56+11=67>>67 minutes.
    - #### 67
- 第 1 个实例：Pavel takes the yearly pictures at a school. For one class of 22 pupils he needs 3 minutes for the portrait of each pupil and 10 minutes for the picture of the whole class. How many minutes does one class take?（答案 76）

## T289

- 本版改动：加条件。
- 题目：On the computer of Pavel, one second of an animated film takes 4 minutes to render. A clip is 90 seconds long, and 2 such computers share the job equally. How many hours does the rendering take?
- 解答：
    - On a single computer the clip would take 4*90 = <<4*90=360>>360 minutes.
    - With 2 computers it takes 360/2 = <<360/2=180>>180 minutes.
    - That is 180/60 = <<180/60=3>>3 hours.
    - #### 3
- 第 1 个实例：On the computer of Ethan, one second of an animated film takes 8 minutes to render. A clip is 60 seconds long, and 2 such computers share the job equally. How many hours does the rendering take?（答案 4）

## T290

- 题目：Tariq copies 10 folders onto a backup drive. Each folder holds 100 photos of 20 megabytes each. How many gigabytes do the folders take up, counting 1000 megabytes to a gigabyte?
- 解答：
    - The folders hold 10*100 = <<10*100=1000>>1000 photos.
    - They take up 1000*20 = <<1000*20=20000>>20000 megabytes.
    - That is 20000/1000 = <<20000/1000=20>>20 gigabytes.
    - #### 20
- 第 1 个实例：Hugo copies 5 folders onto a backup drive. Each folder holds 200 photos of 10 megabytes each. How many gigabytes do the folders take up, counting 1000 megabytes to a gigabyte?（答案 10）

## T291

- 题目：On every working day Hannah answers 15 emails before lunch and 11 after lunch. She works 3 days a week. How many emails does she answer in 4 weeks?
- 解答：
    - On a working day Hannah answers 15+11 = <<15+11=26>>26 emails.
    - In a week that is 26*3 = <<26*3=78>>78 emails.
    - In all the weeks it is 78*4 = <<78*4=312>>312 emails.
    - #### 312
- 第 1 个实例：On every working day Sana answers 18 emails before lunch and 15 after lunch. She works 4 days a week. How many emails does she answer in 5 weeks?（答案 660）

## T292

- 题目：The app that Anika wrote is downloaded 400 times in its first week. In each of the following 3 weeks the number of downloads is 60 higher than in the week before. How many times is the app downloaded in the last of these weeks?
- 解答：
    - Over the following weeks the weekly number rises by 3*60 = <<3*60=180>>180.
    - In the last week the app is downloaded 400+180 = <<400+180=580>>580 times.
    - #### 580
- 第 1 个实例：The app that Liam wrote is downloaded 500 times in its first week. In each of the following 5 weeks the number of downloads is 40 higher than in the week before. How many times is the app downloaded in the last of these weeks?（答案 700）

## T293

- 题目：Lena waters 11 rows of lettuce with a drip line. Every hour the line gives each row 6 litres, and the pump runs for 4 hours every night. How many litres of water go onto the lettuce in a week of 7 nights?
- 解答：
    - In an hour the rows get 11*6 = <<11*6=66>>66 litres.
    - In a night they get 66*4 = <<66*4=264>>264 litres.
    - In a week they get 264*7 = <<264*7=1848>>1848 litres.
    - #### 1848
- 第 1 个实例：Gemma waters 18 rows of lettuce with a drip line. Every hour the line gives each row 4 litres, and the pump runs for 2 hours every night. How many litres of water go onto the lettuce in a week of 7 nights?（答案 1008）

## T294

- 本版改动：措辞。
- 题目：It takes 50 litres of sap to make 1 litre of maple syrup. Gemma taps 40 trees, and every tree gives 30 litres of sap in a season. How many litres of syrup does she make?
- 解答：
    - The trees give 40*30 = <<40*30=1200>>1200 litres of sap.
    - That boils down to 1200/50 = <<1200/50=24>>24 litres of syrup.
    - #### 24
- 第 1 个实例：It takes 30 litres of sap to make 1 litre of maple syrup. Maya taps 50 trees, and every tree gives 60 litres of sap in a season. How many litres of syrup does she make?（答案 100）

## T295

- 题目：The mill that Priya runs grinds 150 kilograms of wheat an hour and works 7 hours a day. All of the wheat becomes flour, and the flour goes into bags that take 25 kilograms each. How many bags are filled on one day?
- 解答：
    - In a day the mill grinds 150*7 = <<150*7=1050>>1050 kilograms.
    - That fills 1050/25 = <<1050/25=42>>42 bags.
    - #### 42
- 第 1 个实例：The mill that Tariq runs grinds 100 kilograms of wheat an hour and works 8 hours a day. All of the wheat becomes flour, and the flour goes into bags that take 50 kilograms each. How many bags are filled on one day?（答案 16）

## T296

- 题目：Naomi grows pumpkins in 7 rows of 10 plants, and every plant carries 4 pumpkins. She sets aside 8 pumpkins for a contest and sells all the others for $4 each. How much money do the pumpkins bring in?
- 解答：
    - The field has 7*10 = <<7*10=70>>70 plants.
    - They carry 70*4 = <<70*4=280>>280 pumpkins.
    - For sale there are 280-8 = <<280-8=272>>272 pumpkins.
    - They bring in 272*4 = <<272*4=1088>>1088 dollars.
    - #### 1088
- 第 1 个实例：Pedro grows pumpkins in 8 rows of 8 plants, and every plant carries 3 pumpkins. He sets aside 6 pumpkins for a contest and sells all the others for $6 each. How much money do the pumpkins bring in?（答案 1116）

## T297

- 题目：Leon sells fir trees in December. On the first weekend he sells 45 trees, and on each of the 3 weekends after that he sells 15 trees more than on the first one. How many trees does he sell on those later weekends together?
- 解答：
    - On each later weekend Leon sells 45+15 = <<45+15=60>>60 trees.
    - On the later weekends together he sells 60*3 = <<60*3=180>>180 trees.
    - #### 180
- 第 1 个实例：Quentin sells fir trees in December. On the first weekend he sells 75 trees, and on each of the 4 weekends after that he sells 10 trees more than on the first one. How many trees does he sell on those later weekends together?（答案 340）

## T298

- 题目：Liam mows lawns for $20 a lawn. He mows 4 lawns a week and spends $30 a week on petrol. After how many weeks has he cleared the $300 that a new mower costs?
- 解答：
    - The lawns pay 20*4 = <<20*4=80>>80 dollars a week.
    - After petrol a week leaves 80-30 = <<80-30=50>>50 dollars.
    - The number of weeks needed is 300/50 = <<300/50=6>>6.
    - #### 6
- 第 1 个实例：Leila mows lawns for $15 a lawn. She mows 8 lawns a week and spends $20 a week on petrol. After how many weeks has she cleared the $700 that a new mower costs?（答案 7）

## T299

- 题目：Karl raises 300 young oaks in pots. One in every 6 fails to take root, and the others are sold after two summers for $11 each. How much do the oaks bring in?
- 解答：
    - The number that fails is 300/6 = <<300/6=50>>50.
    - For sale there are 300-50 = <<300-50=250>>250 oaks.
    - They bring in 250*11 = <<250*11=2750>>2750 dollars.
    - #### 2750
- 第 1 个实例：Felix raises 240 young oaks in pots. One in every 5 fails to take root, and the others are sold after two summers for $9 each. How much do the oaks bring in?（答案 1728）

## T300

- 题目：Oscar trims a hedge that is 36 metres long. Every 3 metres of hedge take him 10 minutes. How many minutes does the whole hedge take?
- 解答：
    - The hedge is made up of 36/3 = <<36/3=12>>12 stretches of that length.
    - The whole hedge takes 12*10 = <<12*10=120>>120 minutes.
    - #### 120
- 第 1 个实例：Maya trims a hedge that is 24 metres long. Every 4 metres of hedge take her 8 minutes. How many minutes does the whole hedge take?（答案 48）

## T301

- 题目：Every week Sana cleans a fountain and fishes out the small change that visitors have thrown in: 30 ten-cent pieces and 45 twenty-cent pieces. How many dollars does she fish out in 20 weeks?
- 解答：
    - In a week the coins are worth 30*10+45*20 = <<30*10+45*20=1200>>1200 cents.
    - Over the weeks they are worth 1200*20 = <<1200*20=24000>>24000 cents.
    - In dollars that is 24000/100 = <<24000/100=240>>240.
    - #### 240
- 第 1 个实例：Every week Arjun cleans a fountain and fishes out the small change that visitors have thrown in: 70 ten-cent pieces and 50 twenty-cent pieces. How many dollars does he fish out in 10 weeks?（答案 170）

## T302

- 本版改动：去掉用不到的数字。
- 题目：Ethan counts the traffic on a toll bridge. In an hour 44 lorries and 14 coaches cross, and each of them pays a toll of $4. How much toll is collected in 4 such hours?
- 解答：
    - In an hour 44+14 = <<44+14=58>>58 vehicles pay the toll.
    - They pay 58*4 = <<58*4=232>>232 dollars an hour.
    - In the given hours 232*4 = <<232*4=928>>928 dollars are collected.
    - #### 928
- 第 1 个实例：Sofia counts the traffic on a toll bridge. In an hour 26 lorries and 12 coaches cross, and each of them pays a toll of $7. How much toll is collected in 3 such hours?（答案 798）

## T303

- 题目：The harbour crane that Otto drives lifts one container off a ship every 6 minutes. The ship carries 300 containers. How many hours does it take to unload the ship?
- 解答：
    - Unloading takes 6*300 = <<6*300=1800>>1800 minutes.
    - That is 1800/60 = <<1800/60=30>>30 hours.
    - #### 30
- 第 1 个实例：The harbour crane that Jonas drives lifts one container off a ship every 4 minutes. The ship carries 150 containers. How many hours does it take to unload the ship?（答案 10）

## T304

- 题目：Mira drives a shuttle between the airport and the city centre. A round trip takes 30 minutes, and the shuttle carries 27 passengers in each direction. How many passengers does it carry in a shift of 8 hours?
- 解答：
    - In a shift Mira makes 8*60/30 = <<8*60/30=16>>16 round trips.
    - On a round trip the shuttle carries 27*2 = <<27*2=54>>54 passengers.
    - In a shift it carries 16*54 = <<16*54=864>>864 passengers.
    - #### 864
- 第 1 个实例：Naomi drives a shuttle between the airport and the city centre. A round trip takes 45 minutes, and the shuttle carries 24 passengers in each direction. How many passengers does it carry in a shift of 9 hours?（答案 576）

## T305

- 题目：For a science fair Ivy builds a model of a space station with 8 solar panels. Each panel is made of 10 cells that deliver 25 milliwatts each. How many milliwatts do the panels deliver together?
- 解答：
    - The panels have 8*10 = <<8*10=80>>80 cells.
    - Together they deliver 80*25 = <<80*25=2000>>2000 milliwatts.
    - #### 2000
- 第 1 个实例：For a science fair Paula builds a model of a space station with 7 solar panels. Each panel is made of 6 cells that deliver 20 milliwatts each. How many milliwatts do the panels deliver together?（答案 840）

## T306

- 题目：The planetarium that Pavel directs gives 6 shows a day in a dome with 80 seats. At a typical show 12 seats stay empty, and a ticket costs $9. How much do the tickets of a typical day bring in?
- 解答：
    - A typical show has 80-12 = <<80-12=68>>68 visitors.
    - A typical day has 68*6 = <<68*6=408>>408 visitors.
    - The tickets bring in 408*9 = <<408*9=3672>>3672 dollars.
    - #### 3672
- 第 1 个实例：The planetarium that Sana directs gives 3 shows a day in a dome with 70 seats. At a typical show 5 seats stay empty, and a ticket costs $10. How much do the tickets of a typical day bring in?（答案 1950）

## T307

- 题目：Heidi has an aquarium of 200 litres and replaces a quarter of its water with fresh water every week. How many litres of fresh water does she need over 9 weeks?
- 解答：
    - Every week Heidi replaces 200/4 = <<200/4=50>>50 litres.
    - Over the weeks that is 50*9 = <<50*9=450>>450 litres.
    - #### 450
- 第 1 个实例：Nora has an aquarium of 120 litres and replaces a quarter of its water with fresh water every week. How many litres of fresh water does she need over 7 weeks?（答案 210）

## T308

- 题目：Jamal keeps 2 geckos, and every gecko eats 4 crickets a day. The pet shop sells crickets in tubs of 20. How many tubs do the geckos eat their way through in 15 days?
- 解答：
    - In a day the geckos eat 2*4 = <<2*4=8>>8 crickets.
    - In all the days they eat 8*15 = <<8*15=120>>120 crickets.
    - That is 120/20 = <<120/20=6>>6 tubs.
    - #### 6
- 第 1 个实例：Tessa keeps 5 geckos, and every gecko eats 6 crickets a day. The pet shop sells crickets in tubs of 50. How many tubs do the geckos eat their way through in 30 days?（答案 18）

## T309

- 本版改动：措辞。
- 题目：A racing pigeon that belongs to Anika flies at 80 kilometres an hour. It is set free 240 kilometres from its loft and rests for 15 minutes on the way. How many minutes after being set free does it reach the loft?
- 解答：
    - The flying itself takes 240*60/80 = <<240*60/80=180>>180 minutes.
    - With the rest the pigeon needs 180+15 = <<180+15=195>>195 minutes.
    - #### 195
- 第 1 个实例：A racing pigeon that belongs to Grace flies at 60 kilometres an hour. It is set free 360 kilometres from its loft and rests for 10 minutes on the way. How many minutes after being set free does it reach the loft?（答案 370）

## T310

- 本版改动：措辞。
- 题目：Ethan harnesses one sled dog for every 40 kilograms that the loaded sled weighs. The sled weighs 360 kilograms, and he also takes 2 dogs along as spares. How many dogs does Ethan take in all?
- 解答：
    - Pulling the sled takes 360/40 = <<360/40=9>>9 dogs.
    - With the spares Ethan takes 9+2 = <<9+2=11>>11 dogs.
    - #### 11
- 第 1 个实例：Clara harnesses one sled dog for every 25 kilograms that the loaded sled weighs. The sled weighs 200 kilograms, and she also takes 4 dogs along as spares. How many dogs does Clara take in all?（答案 12）

## T311

- 本版改动：加条件。
- 题目：A helicopter supplies the mountain hut that Sana runs. It can carry 150 kilograms on one flight. For the season the hut needs 12 crates of food that weigh 50 kilograms each. How many flights does the food take if every flight carries a full load?
- 解答：
    - The crates weigh 12*50 = <<12*50=600>>600 kilograms.
    - The food takes 600/150 = <<600/150=4>>4 flights.
    - #### 4
- 第 1 个实例：A helicopter supplies the mountain hut that Nikhil runs. It can carry 300 kilograms on one flight. For the season the hut needs 18 crates of food that weigh 100 kilograms each. How many flights does the food take if every flight carries a full load?（答案 6）

## T312

- 题目：At a lake Nina sells fishing permits. A permit for one day costs $11, and a permit for a week costs $30 less than 7 permits for single days. What do 4 permits for a week cost?
- 解答：
    - Seven permits for single days cost 11*7 = <<11*7=77>>77 dollars.
    - A permit for a week costs 77-30 = <<77-30=47>>47 dollars.
    - The permits cost 47*4 = <<47*4=188>>188 dollars.
    - #### 188
- 第 1 个实例：At a lake Aisha sells fishing permits. A permit for one day costs $12, and a permit for a week costs $10 less than 7 permits for single days. What do 8 permits for a week cost?（答案 592）

## T313

- 题目：At the snack counter of a cinema Priya sells 90 tubs of popcorn before each of the 5 films of an evening. One sack of maize is enough for 30 tubs. How many sacks does the counter use in an evening?
- 解答：
    - In an evening Priya sells 90*5 = <<90*5=450>>450 tubs.
    - That uses 450/30 = <<450/30=15>>15 sacks.
    - #### 15
- 第 1 个实例：At the snack counter of a cinema Zara sells 60 tubs of popcorn before each of the 3 films of an evening. One sack of maize is enough for 60 tubs. How many sacks does the counter use in an evening?（答案 3）

## T314

- 本版改动：去掉用不到的数字。
- 题目：In the circus tent that the crew of Caleb puts up, the benches stand in rings. Ring 1, the innermost, seats 55 people, and every further ring seats 20 people more than the ring inside it. How many people does ring 3 seat?
- 解答：
    - Ring 3 seats 20*2 = <<20*2=40>>40 people more than ring 1.
    - It seats 55+40 = <<55+40=95>>95 people.
    - #### 95
- 第 1 个实例：In the circus tent that the crew of Clara puts up, the benches stand in rings. Ring 1, the innermost, seats 50 people, and every further ring seats 16 people more than the ring inside it. How many people does ring 3 seat?（答案 82）

## T315

- 题目：Arjun gives 4 puppet shows a week for 4 weeks. Each show is watched by 55 people who pay $10 each. One fifth of the ticket money goes to the owner of the hall. How many dollars does the owner of the hall get?
- 解答：
    - Arjun gives 4*4 = <<4*4=16>>16 shows.
    - They are watched by 16*55 = <<16*55=880>>880 people.
    - The ticket money is 880*10 = <<880*10=8800>>8800 dollars.
    - The owner of the hall gets 8800/5 = <<8800/5=1760>>1760 dollars.
    - #### 1760
- 第 1 个实例：Julia gives 3 puppet shows a week for 5 weeks. Each show is watched by 45 people who pay $5 each. One fifth of the ticket money goes to the owner of the hall. How many dollars does the owner of the hall get?（答案 675）

## T316

- 题目：Playing the accordion in the street, Irene collects $18 an hour. She plays for 5 hours on a Friday evening and for 2 hours the next afternoon and pays $25 for a permit that covers both days. How much is left for her?
- 解答：
    - Over the two days Irene plays for 5+2 = <<5+2=7>>7 hours.
    - She collects 7*18 = <<7*18=126>>126 dollars.
    - After the permit 126-25 = <<126-25=101>>101 dollars are left.
    - #### 101
- 第 1 个实例：Playing the accordion in the street, Freya collects $14 an hour. She plays for 3 hours on a Friday evening and for 4 hours the next afternoon and pays $30 for a permit that covers both days. How much is left for her?（答案 68）

## T317

- 题目：The brass band that Jade conducts has 34 players. For a parade every player gets a uniform at $50, and the tailor takes $200 off the whole order. The town pays half of what is left to pay. How many dollars does the band itself pay?
- 解答：
    - Without the reduction the uniforms cost 34*50 = <<34*50=1700>>1700 dollars.
    - With the reduction the order costs 1700-200 = <<1700-200=1500>>1500 dollars.
    - The band itself pays 1500/2 = <<1500/2=750>>750 dollars.
    - #### 750
- 第 1 个实例：The brass band that Nora conducts has 28 players. For a parade every player gets a uniform at $40, and the tailor takes $300 off the whole order. The town pays half of what is left to pay. How many dollars does the band itself pay?（答案 410）

## T318

- 本版改动：措辞。
- 题目：Rosa hires a studio for $50 an hour to record 3 songs. Every song takes 3 hours of recording and 1 hour of mixing in the studio. What does the studio cost?
- 解答：
    - One song takes 3+1 = <<3+1=4>>4 hours.
    - All the songs take 4*3 = <<4*3=12>>12 hours.
    - The studio costs 12*50 = <<12*50=600>>600 dollars.
    - #### 600
- 第 1 个实例：Sofia hires a studio for $55 an hour to record 6 songs. Every song takes 4 hours of recording and 1 hour of mixing in the studio. What does the studio cost?（答案 1650）

## T319

- 本版改动：题意或数字。
- 题目：Before a record fair, Ravi has 4 full shelves with 45 records on each and no other records. At the fair he buys 2 boxes with 15 records in each. How many records does he own now?
- 解答：
    - The full shelves hold 45*4 = <<45*4=180>>180 records.
    - The boxes hold 2*15 = <<2*15=30>>30 records.
    - Ravi now owns 180+30 = <<180+30=210>>210 records.
    - #### 210
- 第 1 个实例：Before a record fair, Irene has 7 full shelves with 50 records on each and no other records. At the fair she buys 4 boxes with 10 records in each. How many records does she own now?（答案 390）

## T320

- 本版改动：措辞。
- 题目：A football sticker album has 32 pages with 10 places on a page. Bella has filled 180 places, and stickers come in packets of 5. How many packets does she still need if every new sticker fills an empty place?
- 解答：
    - The album has 32*10 = <<32*10=320>>320 places.
    - Still empty are 320-180 = <<320-180=140>>140 places.
    - Bella needs 140/5 = <<140/5=28>>28 packets.
    - #### 28
- 第 1 个实例：A football sticker album has 25 pages with 11 places on a page. Leon has filled 125 places, and stickers come in packets of 6. How many packets does he still need if every new sticker fills an empty place?（答案 25）

## T321

- 题目：Jonas hosts a quiz night with 13 teams of 4 players. Every player pays $6 to take part. The winning team receives $50, and the rest of the money goes to a hospice. How much goes to the hospice?
- 解答：
    - The quiz has 13*4 = <<13*4=52>>52 players.
    - They pay 52*6 = <<52*6=312>>312 dollars.
    - To the hospice go 312-50 = <<312-50=262>>262 dollars.
    - #### 262
- 第 1 个实例：Elias hosts a quiz night with 10 teams of 5 players. Every player pays $5 to take part. The winning team receives $40, and the rest of the money goes to a hospice. How much goes to the hospice?（答案 210）

## T322

- 本版改动：去掉用不到的数字。
- 题目：The escape room that Dario runs charges $80 a group. On one Saturday 8 groups play, and Dario pays 3 helpers $70 each for the day. How much is left from that Saturday?
- 解答：
    - The groups pay 80*8 = <<80*8=640>>640 dollars.
    - The helpers are paid 3*70 = <<3*70=210>>210 dollars.
    - From that Saturday 640-210 = <<640-210=430>>430 dollars are left.
    - #### 430
- 第 1 个实例：The escape room that Malik runs charges $65 a group. On one Saturday 7 groups play, and Malik pays 4 helpers $50 each for the day. How much is left from that Saturday?（答案 255）

## T323

- 题目：At a trampoline hall the first hour of jumping costs $14, and every half hour after that costs $6. How much does Finn pay for 3 hours of jumping?
- 解答：
    - After the first hour there are 3-1 = <<3-1=2>>2 more hours.
    - They are 2*2 = <<2*2=4>>4 half hours.
    - The half hours cost 4*6 = <<4*6=24>>24 dollars.
    - In all Finn pays 14+24 = <<14+24=38>>38 dollars.
    - #### 38
- 第 1 个实例：At a trampoline hall the first hour of jumping costs $13, and every half hour after that costs $4. How much does Samir pay for 4 hours of jumping?（答案 37）

## T324

- 题目：Gemma plays a round of 9 holes of crazy golf. On 4 of the holes she needs 2 strokes, and on every other hole she needs 3 strokes. How many strokes does the round take her?
- 解答：
    - The holes with 3 strokes number 9-4 = <<9-4=5>>5.
    - The holes with 2 strokes take 4*2 = <<4*2=8>>8 strokes.
    - The other holes take 5*3 = <<5*3=15>>15 strokes.
    - The round takes 8+15 = <<8+15=23>>23 strokes.
    - #### 23
- 第 1 个实例：Priya plays a round of 18 holes of crazy golf. On 5 of the holes she needs 2 strokes, and on every other hole she needs 3 strokes. How many strokes does the round take her?（答案 49）

## T325

- 题目：Gavin turns 300 litres of milk into cheese every day. It takes 10 litres of milk to make 1 kilogram of cheese, and the cheese sells for $15 a kilogram. How much is one day of cheese worth?
- 解答：
    - A day gives 300/10 = <<300/10=30>>30 kilograms of cheese.
    - It is worth 30*15 = <<30*15=450>>450 dollars.
    - #### 450
- 第 1 个实例：Farah turns 400 litres of milk into cheese every day. It takes 5 litres of milk to make 1 kilogram of cheese, and the cheese sells for $13 a kilogram. How much is one day of cheese worth?（答案 1040）

## T326

- 题目：Leila picks 55 kilograms of tea leaves a day. Once the leaves are dried, they weigh one fifth of what they weighed fresh. How many kilograms of dried tea come from 9 days of picking?
- 解答：
    - One day of picking gives 55/5 = <<55/5=11>>11 kilograms of dried tea.
    - All the days give 11*9 = <<11*9=99>>99 kilograms.
    - #### 99
- 第 1 个实例：Elena picks 30 kilograms of tea leaves a day. Once the leaves are dried, they weigh one fifth of what they weighed fresh. How many kilograms of dried tea come from 5 days of picking?（答案 30）

## T327

- 题目：Liam roasts coffee in batches of 12 kilograms of green beans. In the roaster a batch loses 3 kilograms of weight. The roasted beans are sold in bags of 1 kilogram at $15. How much do 3 batches bring in?
- 解答：
    - A batch gives 12-3 = <<12-3=9>>9 kilograms of roasted beans.
    - The batches give 9*3 = <<9*3=27>>27 bags.
    - The bags bring in 27*15 = <<27*15=405>>405 dollars.
    - #### 405
- 第 1 个实例：Elena roasts coffee in batches of 15 kilograms of green beans. In the roaster a batch loses 4 kilograms of weight. The roasted beans are sold in bags of 1 kilogram at $14. How much do 4 batches bring in?（答案 616）

## T328

- 题目：At the juice stand of Gavin a glass of juice takes 3 oranges. Oranges are bought in crates of 60 at $25 a crate. On a hot day the stand sells 60 glasses. What do the oranges for that day cost?
- 解答：
    - The glasses take 3*60 = <<3*60=180>>180 oranges.
    - That is 180/60 = <<180/60=3>>3 crates.
    - The oranges cost 3*25 = <<3*25=75>>75 dollars.
    - #### 75
- 第 1 个实例：At the juice stand of Sofia a glass of juice takes 4 oranges. Oranges are bought in crates of 120 at $23 a crate. On a hot day the stand sells 120 glasses. What do the oranges for that day cost?（答案 92）

## T329

- 题目：In a noodle bar Ravi pulls 10 portions of noodles out of every kilogram of dough. The bar serves 50 portions at midday and 70 portions in the evening. How many kilograms of dough does Ravi need for the day?
- 解答：
    - In the day the bar serves 50+70 = <<50+70=120>>120 portions.
    - Ravi needs 120/10 = <<120/10=12>>12 kilograms of dough.
    - #### 12
- 第 1 个实例：In a noodle bar Stefan pulls 6 portions of noodles out of every kilogram of dough. The bar serves 70 portions at midday and 80 portions in the evening. How many kilograms of dough does Stefan need for the day?（答案 25）

## T330

- 题目：For a party Hugo rolls 30 sushi rolls and slices each of them into 10 pieces. The pieces are laid out on platters, 12 pieces to a platter. How many platters does Hugo lay out?
- 解答：
    - The rolls give 30*10 = <<30*10=300>>300 pieces.
    - They cover 300/12 = <<300/12=25>>25 platters.
    - #### 25
- 第 1 个实例：For a party Heidi rolls 27 sushi rolls and slices each of them into 8 pieces. The pieces are laid out on platters, 24 pieces to a platter. How many platters does Heidi lay out?（答案 9）

## T331

- 题目：Chloe makes pralines, 32 to a tray, and fills 4 trays. She puts 8 pralines aside for tasting and packs all the others into gift boxes of 10. How many gift boxes does she fill?
- 解答：
    - The trays give 32*4 = <<32*4=128>>128 pralines.
    - For the boxes there are 128-8 = <<128-8=120>>120 pralines.
    - Chloe fills 120/10 = <<120/10=12>>12 gift boxes.
    - #### 12
- 第 1 个实例：Karl makes pralines, 28 to a tray, and fills 5 trays. He puts 4 pralines aside for tasting and packs all the others into gift boxes of 8. How many gift boxes does he fill?（答案 17）

## T332

- 题目：Aisha grows herbs and sells a pot of basil for $6 and a pot of mint for $4. A café orders 7 pots of each kind every week. How much does the café pay Aisha over 12 weeks?
- 解答：
    - One pot of each kind costs 6+4 = <<6+4=10>>10 dollars together.
    - A weekly order costs 10*7 = <<10*7=70>>70 dollars.
    - Over the weeks the café pays 70*12 = <<70*12=840>>840 dollars.
    - #### 840
- 第 1 个实例：Karl grows herbs and sells a pot of basil for $4 and a pot of mint for $2. A café orders 10 pots of each kind every week. How much does the café pay Karl over 10 weeks?（答案 600）

## T333

- 本版改动：措辞。
- 题目：The roof of the house of Amara carries 14 solar panels. On a sunny day each panel produces 4 kilowatt-hours, and the house uses 13 kilowatt-hours of that electricity. The surplus goes into the grid and is paid at 11 cents for each kilowatt-hour. What does a sunny day earn, in cents?
- 解答：
    - The panels produce 14*4 = <<14*4=56>>56 kilowatt-hours.
    - The surplus is 56-13 = <<56-13=43>>43 kilowatt-hours.
    - A sunny day earns 43*11 = <<43*11=473>>473 cents.
    - #### 473
- 第 1 个实例：The roof of the house of Ivan carries 15 solar panels. On a sunny day each panel produces 2 kilowatt-hours, and the house uses 10 kilowatt-hours of that electricity. The surplus goes into the grid and is paid at 15 cents for each kilowatt-hour. What does a sunny day earn, in cents?（答案 300）

## T334

- 题目：In a steady breeze the wind turbine next to the farm of Gemma turns 12 times a minute. How many turns does it make between two inspections that are 6 hours apart?
- 解答：
    - In an hour the turbine makes 12*60 = <<12*60=720>>720 turns.
    - Between the inspections it makes 720*6 = <<720*6=4320>>4320 turns.
    - #### 4320
- 第 1 个实例：In a steady breeze the wind turbine next to the farm of Rafael turns 16 times a minute. How many turns does it make between two inspections that are 8 hours apart?（答案 7680）

## T335

- 题目：The chimney sweep Finn needs 35 minutes for a house and 10 minutes to walk from one house to the next. One morning he sweeps 8 houses one after the other. How many minutes pass from the start at the first house until the last house is done?
- 解答：
    - The sweeping takes 35*8 = <<35*8=280>>280 minutes.
    - Between the houses there are 8-1 = <<8-1=7>>7 walks.
    - The walks take 10*7 = <<10*7=70>>70 minutes.
    - In all 280+70 = <<280+70=350>>350 minutes pass.
    - #### 350
- 第 1 个实例：The chimney sweep Grace needs 50 minutes for a house and 15 minutes to walk from one house to the next. One morning she sweeps 7 houses one after the other. How many minutes pass from the start at the first house until the last house is done?（答案 440）

## T336

- 题目：Hannah sews curtains for 3 windows. Every window gets 2 curtains, and a curtain takes 2 metres of cloth that costs $16 a metre. What does the cloth cost?
- 解答：
    - Hannah sews 3*2 = <<3*2=6>>6 curtains.
    - They take 6*2 = <<6*2=12>>12 metres of cloth.
    - The cloth costs 12*16 = <<12*16=192>>192 dollars.
    - #### 192
- 第 1 个实例：Clara sews curtains for 4 windows. Every window gets 2 curtains, and a curtain takes 4 metres of cloth that costs $12 a metre. What does the cloth cost?（答案 384）

## T337

- 题目：In one week the workshop of Gavin builds 40 bicycles with 2 wheels each and 11 tricycles with 3 wheels each. How many wheels does the workshop need for the week?
- 解答：
    - The bicycles need 40*2 = <<40*2=80>>80 wheels.
    - The tricycles need 11*3 = <<11*3=33>>33 wheels.
    - For the week the workshop needs 80+33 = <<80+33=113>>113 wheels.
    - #### 113
- 第 1 个实例：In one week the workshop of Clara builds 18 bicycles with 2 wheels each and 7 tricycles with 3 wheels each. How many wheels does the workshop need for the week?（答案 57）

## T338

- 题目：At the garage of Liam, fitting winter tyres to one car takes a mechanic 30 minutes. 4 mechanics do nothing else for 5 hours. How many cars get their winter tyres in that time?
- 解答：
    - One mechanic does 5*60/30 = <<5*60/30=10>>10 cars.
    - All the mechanics do 10*4 = <<10*4=40>>40 cars.
    - #### 40
- 第 1 个实例：At the garage of Ethan, fitting winter tyres to one car takes a mechanic 40 minutes. 3 mechanics do nothing else for 4 hours. How many cars get their winter tyres in that time?（答案 18）

## T339

- 本版改动：措辞。
- 题目：On a milk round Aisha delivers to 9 streets with 13 houses in each street. Every house gets 4 bottles, except for 6 houses where nobody is at home and nothing is left. How many bottles does Aisha deliver on the round?
- 解答：
    - The streets have 9*13 = <<9*13=117>>117 houses.
    - Milk goes to 117-6 = <<117-6=111>>111 houses.
    - Aisha delivers 111*4 = <<111*4=444>>444 bottles.
    - #### 444
- 第 1 个实例：On a milk round Finn delivers to 5 streets with 12 houses in each street. Every house gets 3 bottles, except for 4 houses where nobody is at home and nothing is left. How many bottles does Finn deliver on the round?（答案 168）

## T340

- 本版改动：题意或数字。
- 题目：The refuse lorry that Finn drives empties 40 bins in every street and is full when it has taken the contents of 200 bins. How many full loads does the lorry take to the depot for a round of 15 streets?
- 解答：
    - On the round the lorry empties 40*15 = <<40*15=600>>600 bins.
    - It takes 600/200 = <<600/200=3>>3 full loads to the depot.
    - #### 3
- 第 1 个实例：The refuse lorry that Quentin drives empties 30 bins in every street and is full when it has taken the contents of 300 bins. How many full loads does the lorry take to the depot for a round of 20 streets?（答案 2）

## T341

- 本版改动：题意或数字。
- 题目：Lena changes the bulbs of all the street lamps along a ring road that is 1500 metres around. On each of the 2 sides of the road a lamp stands every 25 metres. How many bulbs does Lena change?
- 解答：
    - One side of the road has 1500/25 = <<1500/25=60>>60 lamps.
    - Lena changes 60*2 = <<60*2=120>>120 bulbs.
    - #### 120
- 第 1 个实例：Pedro changes the bulbs of all the street lamps along a ring road that is 900 metres around. On each of the 2 sides of the road a lamp stands every 50 metres. How many bulbs does Pedro change?（答案 36）

## T342

- 题目：The crew of Elena paints the middle line of a road as dashes of 3 metres, each followed by a gap of 6 metres. How many dashes does the crew paint on a stretch of 1080 metres that starts with a dash and ends with a gap?
- 解答：
    - A dash and its gap together are 3+6 = <<3+6=9>>9 metres long.
    - The crew paints 1080/9 = <<1080/9=120>>120 dashes.
    - #### 120
- 第 1 个实例：The crew of Heidi paints the middle line of a road as dashes of 4 metres, each followed by a gap of 8 metres. How many dashes does the crew paint on a stretch of 1260 metres that starts with a dash and ends with a gap?（答案 105）

## T343

- 本版改动：题意或数字。
- 题目：On a day trip the canal boat of Gemma goes through 8 locks. Every lock takes 15 minutes, and the cruising outside the locks takes 180 minutes in all. How many hours does the trip last?
- 解答：
    - The locks take 8*15 = <<8*15=120>>120 minutes.
    - With the cruising the trip lasts 120+180 = <<120+180=300>>300 minutes.
    - That is 300/60 = <<300/60=5>>5 hours.
    - #### 5
- 第 1 个实例：On a day trip the canal boat of Ingrid goes through 9 locks. Every lock takes 20 minutes, and the cruising outside the locks takes 240 minutes in all. How many hours does the trip last?（答案 7）

## T344

- 题目：Leila is the judge of a sandcastle contest with 6 teams. The first prize is $100, the second prize is half as much, and each of the other teams receives $9. How much prize money is paid out?
- 解答：
    - The second prize is 100/2 = <<100/2=50>>50 dollars.
    - The other teams number 6-2 = <<6-2=4>>4.
    - They receive 4*9 = <<4*9=36>>36 dollars together.
    - In all 100+50+36 = <<100+50+36=186>>186 dollars are paid out.
    - #### 186
- 第 1 个实例：Zara is the judge of a sandcastle contest with 12 teams. The first prize is $60, the second prize is half as much, and each of the other teams receives $10. How much prize money is paid out?（答案 190）

## T345

- 题目：Sana gives surfing lessons to groups of 7 learners, and each learner pays $25 for a lesson. She gives 2 lessons a day and pays $100 a day for the boards. How much does a day leave her?
- 解答：
    - One lesson brings in 7*25 = <<7*25=175>>175 dollars.
    - The lessons of a day bring in 175*2 = <<175*2=350>>350 dollars.
    - After the boards a day leaves 350-100 = <<350-100=250>>250 dollars.
    - #### 250
- 第 1 个实例：Amara gives surfing lessons to groups of 5 learners, and each learner pays $30 for a lesson. She gives 4 lessons a day and pays $120 a day for the boards. How much does a day leave her?（答案 480）

## T346

- 题目：Lucas has 30 beach umbrellas to rent out at $6 a day. In a rainy week only one third of the umbrellas are taken on each of the 7 days. How much does that week bring in?
- 解答：
    - On each day 30/3 = <<30/3=10>>10 umbrellas are taken.
    - A day brings in 10*6 = <<10*6=60>>60 dollars.
    - The week brings in 60*7 = <<60*7=420>>420 dollars.
    - #### 420
- 第 1 个实例：Priya has 60 beach umbrellas to rent out at $8 a day. In a rainy week only one third of the umbrellas are taken on each of the 7 days. How much does that week bring in?（答案 1120）

## T347

- 本版改动：去掉用不到的数字。
- 题目：The whale-watching boat that Pavel skippers carries 25 passengers on every trip. On 4 trips of one week no whale shows itself, and every passenger of those trips gets the fare of $40 back. How much money is paid back that week?
- 解答：
    - On those trips there were 4*25 = <<4*25=100>>100 passengers.
    - They are paid back 100*40 = <<100*40=4000>>4000 dollars.
    - #### 4000
- 第 1 个实例：The whale-watching boat that Felix skippers carries 40 passengers on every trip. On 3 trips of one week no whale shows itself, and every passenger of those trips gets the fare of $35 back. How much money is paid back that week?（答案 4200）

## T348

- 题目：The mail boat of Freya leaves port with 100 sacks of mail and calls at 4 islands. At every island 6 sacks are taken off and 4 sacks are taken on. How many sacks are on board after the last island?
- 解答：
    - At every island the load gets smaller by 6-4 = <<6-4=2>>2 sacks.
    - Over all the islands it gets smaller by 2*4 = <<2*4=8>>8 sacks.
    - After the last island 100-8 = <<100-8=92>>92 sacks are on board.
    - #### 92
- 第 1 个实例：The mail boat of Rafael leaves port with 150 sacks of mail and calls at 7 islands. At every island 10 sacks are taken off and 3 sacks are taken on. How many sacks are on board after the last island?（答案 101）

## T349

- 本版改动：措辞。
- 题目：The hot-air balloon that Irene pilots burns 50 litres of gas an hour. It carries 5 cylinders with 60 litres of gas in each, and 50 litres in total must always be kept in reserve. For how many hours can the balloon stay up?
- 解答：
    - The cylinders hold 5*60 = <<5*60=300>>300 litres.
    - Usable are 300-50 = <<300-50=250>>250 litres.
    - The balloon can stay up for 250/50 = <<250/50=5>>5 hours.
    - #### 5
- 第 1 个实例：The hot-air balloon that Opal pilots burns 30 litres of gas an hour. It carries 3 cylinders with 80 litres of gas in each, and 60 litres in total must always be kept in reserve. For how many hours can the balloon stay up?（答案 6）

## T350

- 题目：At a parachute club the plane takes up 8 jumpers on every flight. For an open day Andre has a list of 16 people, and each of them wants to jump 4 times. How many flights does the plane make if every flight is full?
- 解答：
    - The people on the list want 16*4 = <<16*4=64>>64 jumps.
    - The plane makes 64/8 = <<64/8=8>>8 flights.
    - #### 8
- 第 1 个实例：At a parachute club the plane takes up 12 jumpers on every flight. For an open day Tessa has a list of 24 people, and each of them wants to jump 3 times. How many flights does the plane make if every flight is full?（答案 6）

## T351

- 本版改动：加条件。
- 题目：At a kite festival Farah hands out string. Every kite gets a piece of 25 metres, and Farah has 4 reels with 100 metres on each reel. For how many kites is there enough string?
- 解答：
    - The reels hold 4*100 = <<4*100=400>>400 metres of string.
    - That is enough for 400/25 = <<400/25=16>>16 kites.
    - #### 16
- 第 1 个实例：At a kite festival Sana hands out string. Every kite gets a piece of 50 metres, and Sana has 9 reels with 500 metres on each reel. For how many kites is there enough string?（答案 90）

## T352

- 题目：At a drinks table of a city run Nina sets out cups of water in 15 rows of 40. The runners grab 20 cups a minute, and nobody refills the table. After how many minutes are all the cups gone?
- 解答：
    - On the table stand 15*40 = <<15*40=600>>600 cups.
    - They are gone after 600/20 = <<600/20=30>>30 minutes.
    - #### 30
- 第 1 个实例：At a drinks table of a city run Pavel sets out cups of water in 10 rows of 30. The runners grab 50 cups a minute, and nobody refills the table. After how many minutes are all the cups gone?（答案 6）

## T353

- 本版改动：措辞。
- 题目：In a triathlon Irene swims for 29 minutes, then cycles 40 kilometres at a steady 30 kilometres per hour and finally runs for 47 minutes, with no time lost between the stages. How many minutes does the whole race take her?
- 解答：
    - At 30 kilometres per hour every kilometre takes 2 minutes, so the cycling takes 40*2 = <<40*2=80>>80 minutes.
    - The whole race takes 29+80+47 = <<29+80+47=156>>156 minutes.
    - #### 156
- 第 1 个实例：In a triathlon Nora swims for 19 minutes, then cycles 25 kilometres at a steady 30 kilometres per hour and finally runs for 49 minutes, with no time lost between the stages. How many minutes does the whole race take her?（答案 118）

## T354

- 本版改动：去掉用不到的数字。
- 题目：The relay team that Farah trains runs a race of 6 legs. Every leg takes 51 seconds, except for the last one, which is 2 seconds faster. How many seconds does the team need for the whole race?
- 解答：
    - At the usual pace the legs would take 6*51 = <<6*51=306>>306 seconds.
    - With the faster last leg the team needs 306-2 = <<306-2=304>>304 seconds.
    - #### 304
- 第 1 个实例：The relay team that Liam trains runs a race of 5 legs. Every leg takes 24 seconds, except for the last one, which is 3 seconds faster. How many seconds does the team need for the whole race?（答案 117）

## T355

- 题目：At an archery meeting Jonas shoots 6 ends of 5 arrows. 4 arrows land in the gold and score 10 points each, 4 arrows miss the target and score nothing, and every other arrow scores 5 points. What is the total score?
- 解答：
    - Jonas shoots 6*5 = <<6*5=30>>30 arrows.
    - The arrows that score 5 points number 30-4-4 = <<30-4-4=22>>22.
    - The arrows in the gold score 4*10 = <<4*10=40>>40 points.
    - The total score is 22*5+40 = <<22*5+40=150>>150 points.
    - #### 150
- 第 1 个实例：At an archery meeting Jade shoots 3 ends of 3 arrows. 3 arrows land in the gold and score 10 points each, 2 arrows miss the target and score nothing, and every other arrow scores 5 points. What is the total score?（答案 50）

## T356

- 题目：The riding school that Samir owns has 11 horses. Every horse is used for 4 lessons a day at $35 a lesson, and keeping a horse costs $35 a day. How much does the school clear in a day?
- 解答：
    - One horse brings in 4*35 = <<4*35=140>>140 dollars a day.
    - After its keep it clears 140-35 = <<140-35=105>>105 dollars.
    - The school clears 105*11 = <<105*11=1155>>1155 dollars a day.
    - #### 1155
- 第 1 个实例：The riding school that Arjun owns has 14 horses. Every horse is used for 3 lessons a day at $40 a lesson, and keeping a horse costs $45 a day. How much does the school clear in a day?（答案 1050）
