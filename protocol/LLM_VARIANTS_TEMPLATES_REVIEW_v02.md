# E9 自写模板的审阅清单（v02）

2026-11-27。共 100 个模板，由 `scripts/llm_variants_templates_v01.py` 生成；下面每个模板给出第 0 个实例的两种说法和解答，以及第 1 个实例的说法一。模板尚未冻结。v01 的清单保留不改。

## 与 v01 相比的改动

1. **措辞改了 24 个模板**：T003、T007、T012、T013、T025、T029、T031、T032、T033、T034、T039、T050、T056、T057、T061、T067、T070、T072、T074、T075、T083、T090、T093、T096。每个模板下面的“本版改动”一行写了改的是什么。
2. **T063 的数字范围改了**（措辞未改），它的第 0 个实例随之不同。
3. **实例的规则收紧**：第 k 个实例的每一个数字都与第 k − 1 个实例同一位置的数字不同（原来只要求整组数字不完全相同）。因此 56 个模板的第 1 个实例换了数字；除 T063 外，第 0 个实例的名字和数字都没有变。

只需要重看第 1 项的模板和 T063：改后的两种说法是否通顺、无歧义、是同一道题。

程序已经核对过的内容：每一步算式的数值、答案是正整数、两种说法都包含全部数字和人名、相邻实例的名字、每个数字和答案都不同、与 GSM8K 全部 8,792 道题的比对（最长的相同词串 8 个词，均为这类题的套话）。

## T001

- 说法一：Samir buys 5 boxes of pencils for the art club. Each box holds 7 pencils. He gives 12 pencils to a new member. How many pencils does Samir have left?
- 说法二：Each box of pencils for the art club holds 7 pencils, and Samir buys 5 boxes. After he hands 12 pencils to a new member, how many pencils does Samir still have?
- 解答：
    - The boxes hold 5*7 = <<5*7=35>>35 pencils in total.
    - After giving some away, Samir has 35-12 = <<35-12=23>>23 pencils left.
    - #### 23
- 第 1 个实例（说法一）：Tobias buys 6 boxes of pencils for the art club. Each box holds 11 pencils. He gives 7 pencils to a new member. How many pencils does Tobias have left?（答案 59）

## T002

- 说法一：Samir bakes 5 trays of muffins in the morning, with 11 muffins on each tray. By noon, 15 muffins have been sold. How many muffins are still unsold?
- 说法二：By noon, 15 of the muffins that Samir baked in the morning have been sold. He baked 5 trays, and every tray carried 11 muffins. How many muffins remain unsold?
- 解答：
    - Samir baked 5*11 = <<5*11=55>>55 muffins.
    - The number still unsold is 55-15 = <<55-15=40>>40.
    - #### 40
- 第 1 个实例（说法一）：Kira bakes 6 trays of muffins in the morning, with 12 muffins on each tray. By noon, 14 muffins have been sold. How many muffins are still unsold?（答案 58）

## T003

- 本版改动：说法一：“each shelf holds” 可读成容量，改为书的实际数量。
- 说法一：The reading room that Andre looks after has 6 shelves, and there are 45 books on every shelf. Another 24 books are waiting on a cart. How many books are in the reading room in total?
- 说法二：Andre looks after a reading room where 24 books are waiting on a cart. The room also has 6 shelves with 45 books on each. In total, how many books are in the room?
- 解答：
    - The shelves hold 6*45 = <<6*45=270>>270 books.
    - With the cart, the room has 270+24 = <<270+24=294>>294 books.
    - #### 294
- 第 1 个实例（说法一）：The reading room that Julia looks after has 12 shelves, and there are 41 books on every shelf. Another 26 books are waiting on a cart. How many books are in the reading room in total?（答案 518）

## T004

- 说法一：Grace keeps 8 hens, and each hen lays 6 eggs a week. She packs all the eggs from 2 weeks into cartons that hold 12 eggs each. How many cartons does Grace fill?
- 说法二：Cartons that hold 12 eggs each are what Grace uses for packing. She has 8 hens, each laying 6 eggs a week, and packs everything laid over 2 weeks. How many cartons get filled?
- 解答：
    - Each week the hens lay 8*6 = <<8*6=48>>48 eggs.
    - Over the whole period that is 48*2 = <<48*2=96>>96 eggs.
    - The number of cartons filled is 96/12 = <<96/12=8>>8.
    - #### 8
- 第 1 个实例（说法一）：Kofi keeps 7 hens, and each hen lays 4 eggs a week. He packs all the eggs from 3 weeks into cartons that hold 6 eggs each. How many cartons does Kofi fill?（答案 14）

## T005

- 说法一：Opal plants 8 rows of tomato seedlings with 14 seedlings in each row. A cold night kills 11 of them, and she later plants 8 new ones. How many tomato seedlings are growing now?
- 说法二：After a cold night killed 11 tomato seedlings, Opal planted 8 new ones. She had started with 8 rows of 14 seedlings each. How many seedlings are growing now?
- 解答：
    - Opal planted 8*14 = <<8*14=112>>112 seedlings at first.
    - After the cold night 112-11 = <<112-11=101>>101 were left.
    - With the new ones there are 101+8 = <<101+8=109>>109 seedlings.
    - #### 109
- 第 1 个实例（说法一）：Chloe plants 9 rows of tomato seedlings with 10 seedlings in each row. A cold night kills 3 of them, and she later plants 2 new ones. How many tomato seedlings are growing now?（答案 89）

## T006

- 说法一：Liam organises a class trip for 28 students and 3 teachers. A student ticket costs $4 and a teacher ticket costs $12. How much do all the tickets cost together?
- 说法二：For a class trip, Liam needs tickets for 3 teachers at $12 each and for 28 students at $4 each. What is the total cost of the tickets?
- 解答：
    - The student tickets cost 28*4 = <<28*4=112>>112 dollars.
    - The teacher tickets cost 3*12 = <<3*12=36>>36 dollars.
    - Together the tickets cost 112+36 = <<112+36=148>>148 dollars.
    - #### 148
- 第 1 个实例（说法一）：Mira organises a class trip for 23 students and 4 teachers. A student ticket costs $6 and a teacher ticket costs $10. How much do all the tickets cost together?（答案 178）

## T007

- 本版改动：说法二：原句 “hours are ridden” 不通，且逆风只在说法一里；改为两段时间都写明、后一段逆风。
- 说法一：Oscar cycles for 2 hours at 17 kilometres per hour and then, into the wind, for 2 hours at 8 kilometres per hour. How many kilometres does he cycle in total?
- 说法二：On a windy day Oscar first rides for 2 hours at a speed of 17 kilometres per hour, and after that for 2 more hours against the wind at 8 kilometres per hour. What total distance, in kilometres, does he cover?
- 解答：
    - The first part is 17*2 = <<17*2=34>>34 kilometres.
    - The second part is 8*2 = <<8*2=16>>16 kilometres.
    - In total Oscar cycles 34+16 = <<34+16=50>>50 kilometres.
    - #### 50
- 第 1 个实例（说法一）：Otto cycles for 4 hours at 12 kilometres per hour and then, into the wind, for 3 hours at 9 kilometres per hour. How many kilometres does he cycle in total?（答案 75）

## T008

- 说法一：Sofia is saving for a telescope priced at $190. She has $50 in a jar, and an aunt adds $25 as a gift. The rest will come from $5 of pocket money each week. How many weeks of pocket money are needed?
- 说法二：A telescope priced at $190 is what Sofia is saving for. Each week brings $5 of pocket money. An aunt gives $25, and $50 is in a jar already. For how many weeks must the pocket money be saved?
- 解答：
    - With the gift Sofia has 50+25 = <<50+25=75>>75 dollars.
    - She still needs 190-75 = <<190-75=115>>115 dollars.
    - That takes 115/5 = <<115/5=23>>23 weeks of pocket money.
    - #### 23
- 第 1 个实例（说法一）：Marco is saving for a telescope priced at $210. He has $45 in a jar, and an aunt adds $30 as a gift. The rest will come from $15 of pocket money each week. How many weeks of pocket money are needed?（答案 9）

## T009

- 说法一：Ingrid works 4 days at a market stall, 4 hours each day, for $12 an hour. Out of the pay she spends $19 on a rail pass. How much of the pay is left?
- 说法二：A market stall pays Ingrid $12 an hour. She works there 4 hours a day for 4 days and then buys a rail pass for $19 from the pay. How much money remains?
- 解答：
    - Ingrid works 4*4 = <<4*4=16>>16 hours.
    - The pay is 16*12 = <<16*12=192>>192 dollars.
    - After the rail pass 192-19 = <<192-19=173>>173 dollars are left.
    - #### 173
- 第 1 个实例（说法一）：Liam works 5 days at a market stall, 6 hours each day, for $14 an hour. Out of the pay he spends $37 on a rail pass. How much of the pay is left?（答案 383）

## T010

- 说法一：Nina is painting 4 rooms. Each room has 35 square metres of wall, and one tin of paint covers 10 square metres. How many tins does she need?
- 说法二：One tin of paint covers 10 square metres. Nina has 4 rooms to paint, each with 35 square metres of wall. How many tins are needed for the job?
- 解答：
    - The walls measure 4*35 = <<4*35=140>>140 square metres in total.
    - The number of tins needed is 140/10 = <<140/10=14>>14.
    - #### 14
- 第 1 个实例（说法一）：Lucy is painting 3 rooms. Each room has 30 square metres of wall, and one tin of paint covers 15 square metres. How many tins does she need?（答案 6）

## T011

- 说法一：Victor tiles a hallway that is 5 metres long and 4 metres wide. Every square metre takes 10 tiles, and a tile costs $3. How much do the tiles cost?
- 说法二：Tiles at $3 apiece are laid by Victor in a hallway measuring 5 metres by 4 metres. Each square metre needs 10 tiles. What do the tiles cost altogether?
- 解答：
    - The hallway is 5*4 = <<5*4=20>>20 square metres.
    - It needs 20*10 = <<20*10=200>>200 tiles.
    - The tiles cost 200*3 = <<200*3=600>>600 dollars.
    - #### 600
- 第 1 个实例（说法一）：Julia tiles a hallway that is 3 metres long and 5 metres wide. Every square metre takes 12 tiles, and a tile costs $4. How much do the tiles cost?（答案 720）

## T012

- 本版改动：说法二：“pass before … is finished” 有差一天的歧义，改为问剩下的部分要几天。
- 说法一：Freya is reading a novel of 420 pages. For 4 days she reads 15 pages a day, and after that 20 pages a day. How many more days does she need to finish the novel?
- 说法二：A novel has 420 pages. During the first 4 days Freya gets through 15 pages daily; from then on the pace is 20 pages daily. How many further days does the rest of the novel take?
- 解答：
    - In the first days Freya reads 15*4 = <<15*4=60>>60 pages.
    - That leaves 420-60 = <<420-60=360>>360 pages.
    - At the new pace this takes 360/20 = <<360/20=18>>18 more days.
    - #### 18
- 第 1 个实例（说法一）：Pedro is reading a novel of 320 pages. For 8 days he reads 20 pages a day, and after that 10 pages a day. How many more days does he need to finish the novel?（答案 16）

## T013

- 本版改动：说法一：问句改为 “What will their combined age be”。
- 说法一：Lena is 8 years old, and Ravi is 8 years older than Lena. What will their combined age be in 5 years?
- 说法二：Ravi is 8 years older than Lena, who is 8 years old now. In 5 years, what will their two ages add up to?
- 解答：
    - Ravi is 8+8 = <<8+8=16>>16 years old now.
    - Their ages now add up to 8+16 = <<8+16=24>>24.
    - By then each of the two is older, so the sum is 24+2*5 = <<24+2*5=34>>34.
    - #### 34
- 第 1 个实例（说法一）：Ivan is 11 years old, and Tessa is 6 years older than Ivan. What will their combined age be in 2 years?（答案 32）

## T014

- 说法一：Elias has 17 stamps. Marco has 2 times as many stamps as Elias, and their cousin has 19 stamps. How many stamps do the three of them have together?
- 说法二：A cousin of Elias and Marco owns 19 stamps. Elias owns 17, and Marco owns 2 times as many as Elias. What is the total number of stamps the three own?
- 解答：
    - Marco has 17*2 = <<17*2=34>>34 stamps.
    - Together they have 17+34+19 = <<17+34+19=70>>70 stamps.
    - #### 70
- 第 1 个实例（说法一）：Bella has 26 stamps. Nora has 3 times as many stamps as Bella, and their cousin has 12 stamps. How many stamps do the three of them have together?（答案 116）

## T015

- 说法一：A winter coat is priced at $80. Lena has a voucher for 10% off. How much does she pay for the coat?
- 说法二：Lena uses a voucher that takes 10% off the price of a winter coat. The coat is marked at $80. What does she pay?
- 解答：
    - The voucher takes off 80*10/100 = <<80*10/100=8>>8 dollars.
    - Lena pays 80-8 = <<80-8=72>>72 dollars.
    - #### 72
- 第 1 个实例（说法一）：A winter coat is priced at $200. Leila has a voucher for 30% off. How much does she pay for the coat?（答案 140）

## T016

- 说法一：Daniel cuts a tray of fudge into 96 pieces and divides them into 3 equal shares. One share is eaten by guests, and 2 more pieces go to a neighbour. How many pieces are left?
- 说法二：A tray of fudge is cut into 96 pieces by Daniel. The pieces are split into 3 equal shares, of which guests eat one. A neighbour then receives 2 pieces. How many pieces remain?
- 解答：
    - One share is 96/3 = <<96/3=32>>32 pieces.
    - After the guests there are 96-32 = <<96-32=64>>64 pieces.
    - After the neighbour's pieces 64-2 = <<64-2=62>>62 are left.
    - #### 62
- 第 1 个实例（说法一）：Ivy cuts a tray of fudge into 48 pieces and divides them into 2 equal shares. One share is eaten by guests, and 5 more pieces go to a neighbour. How many pieces are left?（答案 19）

## T017

- 说法一：Caleb scores 83, 84 and 94 points in three rounds of a quiz. What is his average score per round?
- 说法二：In a quiz with three rounds, the scores of Caleb are 83, 84 and 94 points. What is the mean number of points per round?
- 解答：
    - The three scores add up to 83+84+94 = <<83+84+94=261>>261.
    - The average is 261/3 = <<261/3=87>>87 points.
    - #### 87
- 第 1 个实例（说法一）：Freya scores 69, 80 and 70 points in three rounds of a quiz. What is her average score per round?（答案 73）

## T018

- 说法一：Naomi buys 4 notebooks at $5 each and 3 pens at $1 each. She pays with $40. How much change does she get?
- 说法二：At the stationery shop Naomi hands over $40. The purchase is 3 pens costing $1 each and 4 notebooks costing $5 each. How much money comes back as change?
- 解答：
    - The notebooks cost 4*5 = <<4*5=20>>20 dollars.
    - The pens cost 3*1 = <<3*1=3>>3 dollars.
    - The change is 40-20-3 = <<40-20-3=17>>17 dollars.
    - #### 17
- 第 1 个实例（说法一）：Leila buys 3 notebooks at $6 each and 4 pens at $2 each. She pays with $50. How much change does she get?（答案 24）

## T019

- 说法一：Leon drives 200 kilometres to visit relatives. The car goes 10 kilometres on one litre of fuel, and fuel costs $3 a litre. How much does the fuel for the drive cost?
- 说法二：Fuel costs $3 a litre, and the car of Leon travels 10 kilometres per litre. He makes a drive of 200 kilometres to see relatives. What is the fuel bill for the drive?
- 解答：
    - The drive uses 200/10 = <<200/10=20>>20 litres of fuel.
    - The fuel costs 20*3 = <<20*3=60>>60 dollars.
    - #### 60
- 第 1 个实例（说法一）：Samir drives 400 kilometres to visit relatives. The car goes 8 kilometres on one litre of fuel, and fuel costs $2 a litre. How much does the fuel for the drive cost?（答案 100）

## T020

- 说法一：A batch of flatbread needs 4 cups of flour. Irene wants to bake 7 batches and has 9 cups of flour at home. How many more cups of flour must she buy?
- 说法二：Irene has 9 cups of flour at home and plans 7 batches of flatbread, each needing 4 cups. How many cups of flour are still missing?
- 解答：
    - The batches need 4*7 = <<4*7=28>>28 cups of flour.
    - Irene must buy 28-9 = <<28-9=19>>19 more cups.
    - #### 19
- 第 1 个实例（说法一）：A batch of flatbread needs 2 cups of flour. Ingrid wants to bake 6 batches and has 3 cups of flour at home. How many more cups of flour must she buy?（答案 9）

## T021

- 说法一：Jonas has 47 stickers. He buys 6 packs with 10 stickers in each and then gives 14 stickers to Sana. How many stickers does Jonas have now?
- 说法二：After buying 6 packs of 10 stickers each, Jonas gives Sana 14 stickers. Before the purchase Jonas owned 47 stickers. How many does Jonas own now?
- 解答：
    - The packs contain 6*10 = <<6*10=60>>60 stickers.
    - Then Jonas has 47+60 = <<47+60=107>>107 stickers.
    - After the gift Jonas has 107-14 = <<107-14=93>>93 stickers.
    - #### 93
- 第 1 个实例（说法一）：Jamal has 55 stickers. He buys 3 packs with 7 stickers in each and then gives 15 stickers to Chloe. How many stickers does Jamal have now?（答案 61）

## T022

- 说法一：Stefan brings 29 marbles and Clara brings 23 marbles. They pool the marbles and share them equally among 2 teams. How many marbles does each team get?
- 说法二：For a game, 2 teams share a pool of marbles equally. The pool is made of 29 marbles from Stefan and 23 marbles from Clara. How many marbles go to each team?
- 解答：
    - The pool has 29+23 = <<29+23=52>>52 marbles.
    - Each team gets 52/2 = <<52/2=26>>26 marbles.
    - #### 26
- 第 1 个实例（说法一）：Freya brings 39 marbles and Leila brings 21 marbles. They pool the marbles and share them equally among 4 teams. How many marbles does each team get?（答案 15）

## T023

- 说法一：Liam catches 3 fish an hour for 5 hours and releases 2 of them. Each fish that he keeps weighs 3 kilograms. How many kilograms of fish does Liam take home?
- 说法二：On a fishing trip lasting 5 hours, Liam lands 3 fish every hour. He lets 2 fish go, and the rest weigh 3 kilograms each. What weight of fish, in kilograms, goes home with him?
- 解答：
    - Liam catches 3*5 = <<3*5=15>>15 fish.
    - He keeps 15-2 = <<15-2=13>>13 fish.
    - They weigh 13*3 = <<13*3=39>>39 kilograms.
    - #### 39
- 第 1 个实例（说法一）：Hannah catches 5 fish an hour for 4 hours and releases 4 of them. Each fish that she keeps weighs 2 kilograms. How many kilograms of fish does Hannah take home?（答案 32）

## T024

- 说法一：A scarf needs 220 rows of knitting. Pedro has finished 100 rows and knits 10 rows every evening. How many evenings until the scarf is done?
- 说法二：Pedro knits 10 rows of a scarf every evening. So far 100 rows are finished, and the whole scarf takes 220 rows. How many more evenings of knitting are needed?
- 解答：
    - There are 220-100 = <<220-100=120>>120 rows still to knit.
    - That takes 120/10 = <<120/10=12>>12 evenings.
    - #### 12
- 第 1 个实例（说法一）：A scarf needs 120 rows of knitting. Lena has finished 80 rows and knits 20 rows every evening. How many evenings until the scarf is done?（答案 2）

## T025

- 本版改动：说法二：问句补上所问的是钱。
- 说法一：At a fundraiser organised by Lucas, volunteers wash 31 cars and charge $12 per car. Soap and sponges cost $60. How much money does the fundraiser make after paying for the supplies?
- 说法二：Lucas organises a car wash to raise funds. Supplies such as soap and sponges cost $60. The volunteers charge $12 a car and wash 31 cars. How much money is left once the supplies are paid for?
- 解答：
    - The car wash takes in 31*12 = <<31*12=372>>372 dollars.
    - After the supplies it makes 372-60 = <<372-60=312>>312 dollars.
    - #### 312
- 第 1 个实例（说法一）：At a fundraiser organised by Bruno, volunteers wash 30 cars and charge $11 per car. Soap and sponges cost $49. How much money does the fundraiser make after paying for the supplies?（答案 281）

## T026

- 说法一：Ivan sells 57 cups of lemonade at $2 a cup. The lemons cost $25 and the sugar cost $8. What is the profit?
- 说法二：For a lemonade stand, Ivan spends $25 on lemons and $8 on sugar. He then sells 57 cups for $2 each. How much profit is made?
- 解答：
    - The sales bring in 57*2 = <<57*2=114>>114 dollars.
    - The ingredients cost 25+8 = <<25+8=33>>33 dollars.
    - The profit is 114-33 = <<114-33=81>>81 dollars.
    - #### 81
- 第 1 个实例（说法一）：Tessa sells 37 cups of lemonade at $3 a cup. The lemons cost $23 and the sugar cost $10. What is the profit?（答案 78）

## T027

- 说法一：Zara picks 4 paperbacks that cost $12 each. At the till she uses a coupon worth $7. How much does she pay?
- 说法二：A coupon worth $7 is applied when Zara pays for 4 paperbacks. Each paperback costs $12. What is the amount due?
- 解答：
    - The paperbacks cost 4*12 = <<4*12=48>>48 dollars.
    - With the coupon Zara pays 48-7 = <<48-7=41>>41 dollars.
    - #### 41
- 第 1 个实例（说法一）：Paula picks 6 paperbacks that cost $16 each. At the till she uses a coupon worth $5. How much does she pay?（答案 91）

## T028

- 说法一：A shelter where Hugo volunteers has 11 dogs. Each dog eats 2 cups of dry food a day, and a bag holds 42 cups. How many bags are used in 21 days?
- 说法二：Hugo volunteers at a shelter that feeds 11 dogs. A bag of dry food holds 42 cups, and every dog gets 2 cups a day. Over 21 days, how many bags does the shelter go through?
- 解答：
    - The dogs eat 11*2 = <<11*2=22>>22 cups a day.
    - Over the period that is 22*21 = <<22*21=462>>462 cups.
    - This equals 462/42 = <<462/42=11>>11 bags.
    - #### 11
- 第 1 个实例（说法一）：A shelter where Ravi volunteers has 7 dogs. Each dog eats 3 cups of dry food a day, and a bag holds 21 cups. How many bags are used in 7 days?（答案 7）

## T029

- 本版改动：说法一：“Of these” 可指每棵树的苹果，改为 “Of all the apples picked”。
- 说法一：Felix picks apples from 11 trees and gets 60 apples from each tree. Of all the apples picked, 30 are spoiled and thrown away. The rest are packed 10 to a crate. How many crates are filled?
- 说法二：Each of the 11 apple trees that Felix picks gives 60 apples. After 30 spoiled apples are thrown away, the remaining ones go into crates of 10. How many crates does that fill?
- 解答：
    - Felix picks 11*60 = <<11*60=660>>660 apples.
    - The good apples number 660-30 = <<660-30=630>>630.
    - They fill 630/10 = <<630/10=63>>63 crates.
    - #### 63
- 第 1 个实例（说法一）：Oscar picks apples from 9 trees and gets 50 apples from each tree. Of all the apples picked, 10 are spoiled and thrown away. The rest are packed 20 to a crate. How many crates are filled?（答案 22）

## T030

- 说法一：Ingrid sends 16 parcels that weigh 2 kilograms each. The courier charges $4 per kilogram. How much does Ingrid pay for shipping?
- 说法二：A courier charges $4 for every kilogram. Ingrid ships 16 parcels, each weighing 2 kilograms. What is the shipping cost?
- 解答：
    - The parcels weigh 16*2 = <<16*2=32>>32 kilograms together.
    - Shipping costs 32*4 = <<32*4=128>>128 dollars.
    - #### 128
- 第 1 个实例（说法一）：Karl sends 14 parcels that weigh 3 kilograms each. The courier charges $5 per kilogram. How much does Karl pay for shipping?（答案 210）

## T031

- 本版改动：两种说法：统一为现在时；写明没卖出的座位数（原说法二只说座位空着）。解答第 2、3 步的措辞随之改动。
- 说法一：A hall has 24 rows of 16 seats. For the concert that Hannah attends, tickets cost $8 each and all but 31 of the seats are sold. How much money do the tickets bring in?
- 说法二：Hannah goes to a concert where every ticket costs $8. The hall has 24 rows with 16 seats in each, and 31 seats stay unsold. What is the income from the tickets?
- 解答：
    - The hall has 24*16 = <<24*16=384>>384 seats.
    - The seats sold number 384-31 = <<384-31=353>>353.
    - The tickets bring in 353*8 = <<353*8=2824>>2824 dollars.
    - #### 2824
- 第 1 个实例（说法一）：A hall has 19 rows of 24 seats. For the concert that Erin attends, tickets cost $10 each and all but 45 of the seats are sold. How much money do the tickets bring in?（答案 4110）

## T032

- 本版改动：两种说法：泳池里的 “laps” 可指单程或往返，改为 “lengths”。
- 说法一：Andre swims 20 lengths a day in a pool that is 50 metres long. How many metres does he swim in 6 days?
- 说法二：The pool where Andre trains is 50 metres long, and he completes 20 lengths each day. Over 6 days, what distance in metres does he swim?
- 解答：
    - Each day Andre swims 20*50 = <<20*50=1000>>1000 metres.
    - Over the days that is 1000*6 = <<1000*6=6000>>6000 metres.
    - #### 6000
- 第 1 个实例（说法一）：Leila swims 24 lengths a day in a pool that is 25 metres long. How many metres does she swim in 4 days?（答案 2400）

## T033

- 本版改动：两种说法：不再说“一天有多少公里长”；解答第 3 步的措辞随之改动。
- 说法一：Anika sets out on a trail of 41 kilometres. She walks 10 kilometres on the first day and 13 kilometres on the second day, and wants to cover the rest in 3 days of equal distance. How many kilometres must she walk on each of those days?
- 说法二：A trail is 41 kilometres long. After walking 10 kilometres on day one and 13 kilometres on day two, Anika plans to split the remainder evenly over 3 more days. How many kilometres are walked on each of them?
- 解答：
    - After two days Anika has walked 10+13 = <<10+13=23>>23 kilometres.
    - The rest of the trail is 41-23 = <<41-23=18>>18 kilometres.
    - On each remaining day Anika walks 18/3 = <<18/3=6>>6 kilometres.
    - #### 6
- 第 1 个实例（说法一）：Bruno sets out on a trail of 40 kilometres. He walks 14 kilometres on the first day and 10 kilometres on the second day, and wants to cover the rest in 2 days of equal distance. How many kilometres must he walk on each of those days?（答案 8）

## T034

- 本版改动：说法二：问句补上单位（公里）。
- 说法一：A train that Ingrid takes travels at 100 kilometres per hour. The whole journey is 620 kilometres. How many kilometres remain after 2 hours?
- 说法二：Ingrid is on a train journey of 620 kilometres. The train keeps a speed of 100 kilometres per hour. After 2 hours of travel, how far, in kilometres, is there still to go?
- 解答：
    - In that time the train covers 100*2 = <<100*2=200>>200 kilometres.
    - The distance still to go is 620-200 = <<620-200=420>>420 kilometres.
    - #### 420
- 第 1 个实例（说法一）：A train that Omar takes travels at 80 kilometres per hour. The whole journey is 500 kilometres. How many kilometres remain after 4 hours?（答案 180）

## T035

- 说法一：Bella signs up for a phone plan that costs $25 a month and has a one-time activation fee of $40. How much does she pay in the first 12 months?
- 说法二：A phone plan has an activation fee of $40, paid once, and a monthly price of $25. What does Bella pay in total over the first 12 months?
- 解答：
    - The monthly payments come to 25*12 = <<25*12=300>>300 dollars.
    - With the activation fee the total is 300+40 = <<300+40=340>>340 dollars.
    - #### 340
- 第 1 个实例（说法一）：Fatima signs up for a phone plan that costs $23 a month and has a one-time activation fee of $75. How much does she pay in the first 6 months?（答案 213）

## T036

- 说法一：Heidi and Anika book 7 sessions with a trainer who charges $58 per session. They split the cost equally. How much does each of them pay?
- 说法二：A trainer charges $58 a session. Heidi books 7 sessions together with Anika, and the two share the bill evenly. What is the share of each?
- 解答：
    - The sessions cost 58*7 = <<58*7=406>>406 dollars.
    - Each of them pays 406/2 = <<406/2=203>>203 dollars.
    - #### 203
- 第 1 个实例（说法一）：Mateo and Bruno book 4 sessions with a trainer who charges $34 per session. They split the cost equally. How much does each of them pay?（答案 68）

## T037

- 说法一：Tariq needs 550 flyers for a street fair. The printer produces 25 flyers a minute. How many flyers are still missing after 12 minutes of printing?
- 说法二：A printer turns out 25 flyers every minute. Tariq lets it run for 12 minutes, but the street fair needs 550 flyers. How many more flyers have to be printed?
- 解答：
    - In that time the printer makes 25*12 = <<25*12=300>>300 flyers.
    - The number still missing is 550-300 = <<550-300=250>>250.
    - #### 250
- 第 1 个实例（说法一）：Gemma needs 850 flyers for a street fair. The printer produces 20 flyers a minute. How many flyers are still missing after 6 minutes of printing?（答案 730）

## T038

- 说法一：Tobias presses 48 litres of apple juice and fills jugs that hold 3 litres each. Every jug sells for $5. How much money does he get if all the jugs are sold?
- 说法二：Jugs holding 3 litres each are filled from the 48 litres of apple juice that Tobias presses. If each jug is sold for $5, what is the total income?
- 解答：
    - The juice fills 48/3 = <<48/3=16>>16 jugs.
    - Selling them brings in 16*5 = <<16*5=80>>80 dollars.
    - #### 80
- 第 1 个实例（说法一）：Andre presses 54 litres of apple juice and fills jugs that hold 2 litres each. Every jug sells for $4. How much money does he get if all the jugs are sold?（答案 108）

## T039

- 本版改动：说法二：“manages 8 trees” 改为 “manages to plant 8 trees”。
- 说法一：Irene leads 16 volunteers. Each volunteer plants 8 young trees a day. How many trees do the volunteers plant in 2 days?
- 说法二：Over 2 days, a group of 16 volunteers led by Irene plants young trees. Every volunteer manages to plant 8 trees per day. How many trees does the group plant?
- 解答：
    - Each day the group plants 16*8 = <<16*8=128>>128 trees.
    - Over the days that is 128*2 = <<128*2=256>>256 trees.
    - #### 256
- 第 1 个实例（说法一）：Paula leads 19 volunteers. Each volunteer plants 5 young trees a day. How many trees do the volunteers plant in 4 days?（答案 380）

## T040

- 说法一：Chloe harvests 18 jars of honey from each of 4 hives. She keeps 6 jars for the family and sells the rest at $12 a jar. How much does she earn?
- 说法二：Honey from 4 hives fills 18 jars per hive for Chloe. The family keeps 6 jars, and the others are sold for $12 each. What does the sale bring in?
- 解答：
    - The hives give 4*18 = <<4*18=72>>72 jars.
    - Chloe sells 72-6 = <<72-6=66>>66 jars.
    - The earnings are 66*12 = <<66*12=792>>792 dollars.
    - #### 792
- 第 1 个实例（说法一）：Erin harvests 14 jars of honey from each of 6 hives. She keeps 15 jars for the family and sells the rest at $11 a jar. How much does she earn?（答案 759）

## T041

- 说法一：Tessa melts 6 kilograms of wax to make candles. Each candle takes 250 grams of wax and sells for $3. How much are all the candles worth?
- 说法二：Candles that sell for $3 each need 250 grams of wax apiece. Tessa has 6 kilograms of wax and turns all of it into candles. What is their total value?
- 解答：
    - The wax weighs 6*1000 = <<6*1000=6000>>6000 grams.
    - That makes 6000/250 = <<6000/250=24>>24 candles.
    - They are worth 24*3 = <<24*3=72>>72 dollars.
    - #### 72
- 第 1 个实例（说法一）：Nikhil melts 4 kilograms of wax to make candles. Each candle takes 125 grams of wax and sells for $5. How much are all the candles worth?（答案 160）

## T042

- 说法一：In one week Julia does 8 bike repairs at $25 each and also sells 14 inner tubes at $8 each. How much money does she take in that week?
- 说法二：Julia runs a bike workshop. One week's business is 14 inner tubes sold for $8 apiece and 8 repairs charged at $25 apiece. What are the takings for the week?
- 解答：
    - The repairs bring in 8*25 = <<8*25=200>>200 dollars.
    - The tubes bring in 14*8 = <<14*8=112>>112 dollars.
    - The week's takings are 200+112 = <<200+112=312>>312 dollars.
    - #### 312
- 第 1 个实例（说法一）：In one week Jade does 9 bike repairs at $20 each and also sells 10 inner tubes at $5 each. How much money does she take in that week?（答案 230）

## T043

- 说法一：Jonas makes 7 bowls a day for 4 days. In the kiln, 9 bowls crack. The others are sold at $14 each. How much money do the bowls bring in?
- 说法二：After 4 days of making 7 bowls a day, Jonas loses 9 bowls that crack in the kiln. Each remaining bowl sells for $14. What is the income from the bowls?
- 解答：
    - Jonas makes 7*4 = <<7*4=28>>28 bowls.
    - The bowls that survive number 28-9 = <<28-9=19>>19.
    - They bring in 19*14 = <<19*14=266>>266 dollars.
    - #### 266
- 第 1 个实例（说法一）：Hannah makes 8 bowls a day for 6 days. In the kiln, 7 bowls crack. The others are sold at $20 each. How much money do the bowls bring in?（答案 820）

## T044

- 说法一：Jamal has 336 holiday photos. An album page takes 4 photos, and an album has 12 pages. How many albums does he fill?
- 说法二：Albums with 12 pages each are filled by Jamal with holiday photos, 4 to a page. There are 336 photos. How many albums are filled?
- 解答：
    - The photos fill 336/4 = <<336/4=84>>84 pages.
    - That makes 84/12 = <<84/12=7>>7 albums.
    - #### 7
- 第 1 个实例（说法一）：Aisha has 360 holiday photos. An album page takes 6 photos, and an album has 10 pages. How many albums does she fill?（答案 6）

## T045

- 说法一：On a busy evening the café run by Julia has 8 tables in use with 4 players at each. Every player pays a table fee of $6. In addition the café sells drinks for $30 in total. What is the income for the evening?
- 说法二：Julia runs a board game café. One evening drinks bring in $30. On top of that, each of the 4 players at each of the 8 busy tables pays a $6 table fee. How much does the café take in that evening?
- 解答：
    - There are 8*4 = <<8*4=32>>32 players.
    - The table fees come to 32*6 = <<32*6=192>>192 dollars.
    - With the drinks the income is 192+30 = <<192+30=222>>222 dollars.
    - #### 222
- 第 1 个实例（说法一）：On a busy evening the café run by Irene has 14 tables in use with 5 players at each. Every player pays a table fee of $4. In addition the café sells drinks for $70 in total. What is the income for the evening?（答案 350）

## T046

- 说法一：Ivan goes to the cinema in a group of 3 people. Each ticket costs $14, and the group buys snacks for $15 in total. All costs are shared equally. How much does each person pay?
- 说法二：A group of 3 people, one of them Ivan, visits the cinema. Snacks for the whole group cost $15, and tickets are $14 per person. If everything is split evenly, what does one person pay?
- 解答：
    - The tickets cost 3*14 = <<3*14=42>>42 dollars.
    - With the snacks the bill is 42+15 = <<42+15=57>>57 dollars.
    - Each person pays 57/3 = <<57/3=19>>19 dollars.
    - #### 19
- 第 1 个实例（说法一）：Rafael goes to the cinema in a group of 5 people. Each ticket costs $11, and the group buys snacks for $25 in total. All costs are shared equally. How much does each person pay?（答案 16）

## T047

- 说法一：Ivy plans a camping trip for 8 people lasting 5 days. Each person needs 3 litres of water a day, and the water is carried in containers of 10 litres. How many containers are needed?
- 说法二：Water containers of 10 litres are packed for a camping trip planned by Ivy. The trip lasts 5 days, and each of the 8 people needs 3 litres a day. How many containers must be packed?
- 解答：
    - Each day the group needs 8*3 = <<8*3=24>>24 litres.
    - For the trip that is 24*5 = <<24*5=120>>120 litres.
    - The number of containers is 120/10 = <<120/10=12>>12.
    - #### 12
- 第 1 个实例（说法一）：Pavel plans a camping trip for 5 people lasting 4 days. Each person needs 4 litres of water a day, and the water is carried in containers of 20 litres. How many containers are needed?（答案 4）

## T048

- 说法一：Tariq looks after 5 tanks with 11 fish in each. This week 8 new fish arrive and 6 fish are moved to another shop. How many fish does Tariq look after now?
- 说法二：This week 6 fish were moved to another shop and 8 new fish arrived. Before that, Tariq cared for 5 tanks of 11 fish each. How many fish are in his care now?
- 解答：
    - At the start there are 5*11 = <<5*11=55>>55 fish.
    - With the new fish there are 55+8 = <<55+8=63>>63.
    - After the move there are 63-6 = <<63-6=57>>57 fish.
    - #### 57
- 第 1 个实例（说法一）：Gavin looks after 7 tanks with 10 fish in each. This week 10 new fish arrive and 7 fish are moved to another shop. How many fish does Gavin look after now?（答案 73）

## T049

- 说法一：Tessa fills 6 bird feeders. Each feeder uses 100 grams of seed a day. Seed comes in bags of 2000 grams. How many bags does she use in 20 days?
- 说法二：Seed for the 6 bird feeders of Tessa comes in bags of 2000 grams. A feeder goes through 100 grams a day. How many bags are used up over 20 days?
- 解答：
    - The feeders use 6*100 = <<6*100=600>>600 grams a day.
    - Over the period that is 600*20 = <<600*20=12000>>12000 grams.
    - This equals 12000/2000 = <<12000/2000=6>>6 bags.
    - #### 6
- 第 1 个实例（说法一）：Anika fills 8 bird feeders. Each feeder uses 50 grams of seed a day. Seed comes in bags of 3000 grams. How many bags does she use in 30 days?（答案 4）

## T050

- 本版改动：说法二：“of that” 紧跟每头牛的产量，指代不清，改为 “from the whole day's milk”。
- 说法一：Dario milks 9 cows, and each cow gives 20 litres a day. Of one day's milk, 50 litres are sold fresh and the rest is made into cheese. It takes 10 litres of milk to make a kilogram of cheese. How many kilograms of cheese come from one day's milk?
- 说法二：A kilogram of cheese takes 10 litres of milk. Each of the 9 cows that Dario milks gives 20 litres a day; from the whole day's milk, 50 litres are sold fresh, and cheese is made from what remains. How many kilograms of cheese does one day's milk yield?
- 解答：
    - The cows give 9*20 = <<9*20=180>>180 litres a day.
    - The milk for cheese is 180-50 = <<180-50=130>>130 litres.
    - That makes 130/10 = <<130/10=13>>13 kilograms of cheese.
    - #### 13
- 第 1 个实例（说法一）：Opal milks 10 cows, and each cow gives 22 litres a day. Of one day's milk, 100 litres are sold fresh and the rest is made into cheese. It takes 8 litres of milk to make a kilogram of cheese. How many kilograms of cheese come from one day's milk?（答案 15）

## T051

- 说法一：Marco shears 22 sheep and gets 6 kilograms of wool from each. A blanket takes 2 kilograms of wool. How many blankets can be woven?
- 说法二：Weaving one blanket takes 2 kilograms of wool. Marco gets 6 kilograms from each of 22 sheep at shearing. How many blankets does the wool allow?
- 解答：
    - The wool weighs 22*6 = <<22*6=132>>132 kilograms.
    - That is enough for 132/2 = <<132/2=66>>66 blankets.
    - #### 66
- 第 1 个实例（说法一）：Freya shears 12 sheep and gets 5 kilograms of wool from each. A blanket takes 3 kilograms of wool. How many blankets can be woven?（答案 20）

## T052

- 说法一：Leila starts the winter with 500 logs of firewood and burns 10 logs a day. How many logs are left after 20 days?
- 说法二：Burning 10 logs a day, Leila draws on a woodpile of 500 logs. After 20 days, how many logs remain in the pile?
- 解答：
    - In that time Leila burns 10*20 = <<10*20=200>>200 logs.
    - The logs left number 500-200 = <<500-200=300>>300.
    - #### 300
- 第 1 个实例（说法一）：Julia starts the winter with 900 logs of firewood and burns 13 logs a day. How many logs are left after 26 days?（答案 562）

## T053

- 说法一：Gemma builds a garden wall with 15 rows of 60 bricks. She had 1800 bricks delivered. How many bricks are left over?
- 说法二：For a garden wall, 1800 bricks are delivered to Gemma. The wall has 15 rows, each of 60 bricks. How many bricks remain unused?
- 解答：
    - The wall takes 60*15 = <<60*15=900>>900 bricks.
    - The bricks left over number 1800-900 = <<1800-900=900>>900.
    - #### 900
- 第 1 个实例（说法一）：Andre builds a garden wall with 19 rows of 35 bricks. He had 1600 bricks delivered. How many bricks are left over?（答案 935）

## T054

- 说法一：Chloe builds 5 shelf units. Each unit takes 6 boards at $11 a board, and the screws for the whole job cost $15. How much do the materials cost?
- 说法二：Materials for 5 shelf units are bought by Chloe: screws for $15 altogether, and 6 boards per unit at $11 per board. What is the total cost of the materials?
- 解答：
    - The units need 5*6 = <<5*6=30>>30 boards.
    - The boards cost 30*11 = <<30*11=330>>330 dollars.
    - With the screws the materials cost 330+15 = <<330+15=345>>345 dollars.
    - #### 345
- 第 1 个实例（说法一）：Pedro builds 8 shelf units. Each unit takes 7 boards at $9 a board, and the screws for the whole job cost $25. How much do the materials cost?（答案 529）

## T055

- 说法一：Gemma fences a rectangular vegetable plot that is 25 metres long and 6 metres wide. The fence costs $10 per metre. How much does the fence cost?
- 说法二：A fence costing $10 a metre goes around the rectangular vegetable plot of Gemma. The plot measures 25 metres by 6 metres. What is the price of the fence?
- 解答：
    - The plot's perimeter is 2*(25+6) = <<2*(25+6)=62>>62 metres.
    - The fence costs 62*10 = <<62*10=620>>620 dollars.
    - #### 620
- 第 1 个实例（说法一）：Fatima fences a rectangular vegetable plot that is 30 metres long and 9 metres wide. The fence costs $14 per metre. How much does the fence cost?（答案 1092）

## T056

- 本版改动：说法一：“holds … at the start” 可读成容量，改为 “contains”；说法二：问句补上单位（升）。
- 说法一：A tank on the farm of Lucy contains 100 litres at the start. A pump adds 90 litres an hour while a leak loses 15 litres an hour. How many litres are in the tank after 7 hours?
- 说法二：Lucy runs a pump that adds 90 litres an hour to a farm tank, but a leak drains 15 litres an hour. The tank starts with 100 litres. How many litres does it contain after 7 hours?
- 解答：
    - Each hour the tank gains 90-15 = <<90-15=75>>75 litres.
    - Over the hours it gains 75*7 = <<75*7=525>>525 litres.
    - The tank then holds 100+525 = <<100+525=625>>625 litres.
    - #### 625
- 第 1 个实例（说法一）：A tank on the farm of Liam contains 150 litres at the start. A pump adds 50 litres an hour while a leak loses 25 litres an hour. How many litres are in the tank after 6 hours?（答案 300）

## T057

- 本版改动：说法二：问句补上单位（升）。
- 说法一：Ingrid has 6 full rain barrels of 200 litres each and uses 50 litres a day on the garden. How many litres are left after 8 days without rain?
- 说法二：The garden of Ingrid takes 50 litres of water a day from 6 rain barrels, each holding 200 litres and full at the start. With no rain for 8 days, how many litres of water are left?
- 解答：
    - The barrels hold 6*200 = <<6*200=1200>>1200 litres.
    - The garden uses 50*8 = <<50*8=400>>400 litres.
    - The water left is 1200-400 = <<1200-400=800>>800 litres.
    - #### 800
- 第 1 个实例（说法一）：Leon has 5 full rain barrels of 150 litres each and uses 30 litres a day on the garden. How many litres are left after 7 days without rain?（答案 540）

## T058

- 说法一：A park committee chaired by Marco has a budget of $3000. It installs 14 solar lamps along each of 8 paths, and a lamp costs $25. How much of the budget is left?
- 说法二：Marco chairs a park committee that puts solar lamps along 8 paths, 14 lamps on each, at $25 a lamp. The committee started with $3000. How much money remains?
- 解答：
    - The park gets 8*14 = <<8*14=112>>112 lamps.
    - They cost 112*25 = <<112*25=2800>>2800 dollars.
    - The budget left is 3000-2800 = <<3000-2800=200>>200 dollars.
    - #### 200
- 第 1 个实例（说法一）：A park committee chaired by Nikhil has a budget of $4000. It installs 12 solar lamps along each of 4 paths, and a lamp costs $15. How much of the budget is left?（答案 3280）

## T059

- 说法一：Olivia packs 35 school kits for a charity. Each kit contains 3 notebooks and 6 pens. How many items does she pack in total?
- 说法二：For a charity, Olivia fills 35 kits with school supplies: 6 pens and 3 notebooks go into each kit. What is the total number of items packed?
- 解答：
    - One kit holds 3+6 = <<3+6=9>>9 items.
    - All the kits hold 35*9 = <<35*9=315>>315 items.
    - #### 315
- 第 1 个实例（说法一）：Hugo packs 25 school kits for a charity. Each kit contains 4 notebooks and 5 pens. How many items does he pack in total?（答案 225）

## T060

- 说法一：A team of 15 players, captained by Gemma, orders a jersey for every player at $24 each and 8 balls at $30 each. The players share the whole cost equally. How much does each player pay?
- 说法二：Gemma captains a team that buys 8 balls for $30 apiece and one jersey per player for $24 apiece. There are 15 players, and they split the bill evenly. What does one player pay?
- 解答：
    - The jerseys cost 15*24 = <<15*24=360>>360 dollars.
    - The balls cost 8*30 = <<8*30=240>>240 dollars.
    - The whole order costs 360+240 = <<360+240=600>>600 dollars.
    - Each player pays 600/15 = <<600/15=40>>40 dollars.
    - #### 40
- 第 1 个实例（说法一）：A team of 12 players, captained by Aaron, orders a jersey for every player at $22 each and 6 balls at $40 each. The players share the whole cost equally. How much does each player pay?（答案 42）

## T061

- 本版改动：说法一：“takes a group of … to a museum” 没说带队的人要不要买票，改为给这一组人买票。
- 说法一：Leila buys museum tickets for a group of 5 adults and 8 children. An adult ticket costs $14, a child ticket costs $10, and a guide charges $30 for the group. How much does the visit cost?
- 说法二：A museum visit is arranged by Leila for 8 children and 5 adults. The guide's fee for the group is $30. Tickets are $10 per child and $14 per adult. What is the total cost of the visit?
- 解答：
    - The adult tickets cost 5*14 = <<5*14=70>>70 dollars.
    - The child tickets cost 8*10 = <<8*10=80>>80 dollars.
    - With the guide the visit costs 70+80+30 = <<70+80+30=180>>180 dollars.
    - #### 180
- 第 1 个实例（说法一）：Tobias buys museum tickets for a group of 2 adults and 7 children. An adult ticket costs $15, a child ticket costs $9, and a guide charges $35 for the group. How much does the visit cost?（答案 128）

## T062

- 说法一：A taxi charges a base fare of $6 plus $3 for every kilometre. Liam rides 10 kilometres. How much is the fare?
- 说法二：Liam takes a taxi for 10 kilometres. The meter starts at $6 and adds $3 per kilometre. What does the ride cost?
- 解答：
    - The distance charge is 3*10 = <<3*10=30>>30 dollars.
    - The fare is 6+30 = <<6+30=36>>36 dollars.
    - #### 36
- 第 1 个实例（说法一）：A taxi charges a base fare of $5 plus $2 for every kilometre. Leon rides 23 kilometres. How much is the fare?（答案 51）

## T063

- 本版改动：数字范围：每页字数由 250、500 两种改为 200、250、300、400、500 五种（原范围在“每个数字都不同”的规则下凑不出 6 个实例）；措辞未改。
- 说法一：Malik types 40 words a minute. A page of the report holds 200 words. How many pages does he type in 20 minutes?
- 说法二：A report page holds 200 words. Typing at 40 words a minute for 20 minutes, how many pages does Malik produce?
- 解答：
    - Malik types 40*20 = <<40*20=800>>800 words.
    - That fills 800/200 = <<800/200=4>>4 pages.
    - #### 4
- 第 1 个实例（说法一）：Opal types 70 words a minute. A page of the report holds 250 words. How many pages does she type in 25 minutes?（答案 7）

## T064

- 说法一：Julia practises the piano for 40 minutes every day. How many hours of practice is that over 6 days?
- 说法二：Over 6 days, Julia sits at the piano 40 minutes each day. How many hours of practice does that add up to?
- 解答：
    - The practice time is 40*6 = <<40*6=240>>240 minutes.
    - In hours that is 240/60 = <<240/60=4>>4.
    - #### 4
- 第 1 个实例（说法一）：Chloe practises the piano for 50 minutes every day. How many hours of practice is that over 18 days?（答案 15）

## T065

- 说法一：Paula runs a chess tournament with 20 players. In every round each player plays exactly one game. How many games are played in 6 rounds?
- 说法二：In a chess tournament run by Paula, all 20 players are paired off in each round so that everyone plays one game. The tournament lasts 6 rounds. How many games take place?
- 解答：
    - One round has 20/2 = <<20/2=10>>10 games.
    - The tournament has 10*6 = <<10*6=60>>60 games.
    - #### 60
- 第 1 个实例（说法一）：Clara runs a chess tournament with 32 players. In every round each player plays exactly one game. How many games are played in 3 rounds?（答案 48）

## T066

- 说法一：Gavin delivers a newspaper to 70 houses, 5 days a week. He is paid $8 for every 100 papers delivered. How much does he earn in 4 weeks?
- 说法二：For every 100 papers delivered, Gavin earns $8. The round covers 70 houses and runs 5 days a week. What are the earnings after 4 weeks?
- 解答：
    - Each week Gavin delivers 70*5 = <<70*5=350>>350 papers.
    - Over the weeks that is 350*4 = <<350*4=1400>>1400 papers.
    - The earnings are 1400/100*8 = <<1400/100*8=112>>112 dollars.
    - #### 112
- 第 1 个实例（说法一）：Samir delivers a newspaper to 50 houses, 6 days a week. He is paid $12 for every 100 papers delivered. How much does he earn in 3 weeks?（答案 108）

## T067

- 本版改动：两种说法：扎成花束的玫瑰仍在店里，问句改为问没有用掉的玫瑰；解答第 2 步的措辞随之改动。
- 说法一：The flower shop where Bella works starts the day with 260 roses. Bella ties 16 bouquets of 9 roses each. How many loose roses are left?
- 说法二：Bella works in a flower shop and ties 16 bouquets, using 9 roses for each. The shop had 260 roses that morning. How many of the roses remain unused?
- 解答：
    - The bouquets use 16*9 = <<16*9=144>>144 roses.
    - The roses left over number 260-144 = <<260-144=116>>116.
    - #### 116
- 第 1 个实例（说法一）：The flower shop where Pedro works starts the day with 300 roses. Pedro ties 9 bouquets of 8 roses each. How many loose roses are left?（答案 228）

## T068

- 说法一：Lena sells 80 ice cream cones on each of the 5 weekdays and 110 cones on each of the 2 weekend days. A cone costs $4. How much money does she take in over the week?
- 说法二：At $4 a cone, Lena sells ice cream all week: 110 cones on each of the 2 weekend days and 80 cones on each of the 5 weekdays. What are the takings for the week?
- 解答：
    - On the weekdays Lena sells 80*5 = <<80*5=400>>400 cones.
    - On the weekend she sells 110*2 = <<110*2=220>>220 cones.
    - The week's total is 400+220 = <<400+220=620>>620 cones.
    - The takings are 620*4 = <<620*4=2480>>2480 dollars.
    - #### 2480
- 第 1 个实例（说法一）：Amara sells 70 ice cream cones on each of the 5 weekdays and 100 cones on each of the 2 weekend days. A cone costs $3. How much money does she take in over the week?（答案 1650）

## T069

- 说法一：A car park charges $5 for the first hour and $2 for each further hour. Marco parks for 4 hours. How much does he pay?
- 说法二：Marco leaves the car in a car park for 4 hours. The first hour costs $5; every hour after that costs $2. What is the parking fee?
- 解答：
    - After the first hour there are 4-1 = <<4-1=3>>3 further hours.
    - They cost 3*2 = <<3*2=6>>6 dollars.
    - The fee is 5+6 = <<5+6=11>>11 dollars.
    - #### 11
- 第 1 个实例（说法一）：A car park charges $8 for the first hour and $3 for each further hour. Rosa parks for 6 hours. How much does she pay?（答案 23）

## T070

- 本版改动：说法二：“before the limit is reached” 在刚好装满时有差一箱的歧义，改为 “without going over the limit”。
- 说法一：A goods lift can carry 900 kilograms. Omar has loaded 12 boxes that weigh 50 kilograms each. How many more boxes of the same weight can the lift take?
- 说法二：Omar loads boxes of 50 kilograms each into a goods lift with a limit of 900 kilograms. So far 12 boxes are inside. How many additional boxes fit without going over the limit?
- 解答：
    - The loaded boxes weigh 50*12 = <<50*12=600>>600 kilograms.
    - The lift can take 900-600 = <<900-600=300>>300 more kilograms.
    - That is 300/50 = <<300/50=6>>6 more boxes.
    - #### 6
- 第 1 个实例（说法一）：A goods lift can carry 600 kilograms. Julia has loaded 10 boxes that weigh 30 kilograms each. How many more boxes of the same weight can the lift take?（答案 10）

## T071

- 说法一：A scout troop led by Rosa wants to sell 400 raffle tickets. Up to now each of the 11 scouts has sold 23 tickets. How many tickets does the troop still have to sell?
- 说法二：Rosa leads a troop of 11 scouts, each of whom has sold 23 raffle tickets up to now. The troop's goal is 400 tickets. How many tickets short of the goal is the troop?
- 解答：
    - The scouts have sold 11*23 = <<11*23=253>>253 tickets.
    - The tickets still to sell number 400-253 = <<400-253=147>>147.
    - #### 147
- 第 1 个实例（说法一）：A scout troop led by Tariq wants to sell 460 raffle tickets. Up to now each of the 12 scouts has sold 25 tickets. How many tickets does the troop still have to sell?（答案 160）

## T072

- 本版改动：说法一：休息时间补上 “each”。
- 说法一：Mira directs a rehearsal of 7 scenes, and each scene takes 22 minutes. There are 2 breaks of 15 minutes each. How many minutes does the rehearsal last?
- 说法二：A rehearsal directed by Mira includes 2 breaks lasting 15 minutes each. The cast works through 7 scenes at 22 minutes per scene. What is the total length of the rehearsal in minutes?
- 解答：
    - The scenes take 7*22 = <<7*22=154>>154 minutes.
    - The breaks take 2*15 = <<2*15=30>>30 minutes.
    - The rehearsal lasts 154+30 = <<154+30=184>>184 minutes.
    - #### 184
- 第 1 个实例（说法一）：Zara directs a rehearsal of 6 scenes, and each scene takes 16 minutes. There are 3 breaks of 10 minutes each. How many minutes does the rehearsal last?（答案 126）

## T073

- 说法一：Dana jogs 5 laps of a 400-metre track on each of 4 days. How many kilometres does she jog altogether?
- 说法二：On each of 4 days, Dana runs 5 laps around a track that is 400 metres long. What is the total distance in kilometres?
- 解答：
    - Each day Dana jogs 5*400 = <<5*400=2000>>2000 metres.
    - Over the days that is 2000*4 = <<2000*4=8000>>8000 metres.
    - In kilometres this is 8000/1000 = <<8000/1000=8>>8.
    - #### 8
- 第 1 个实例（说法一）：Sofia jogs 10 laps of a 200-metre track on each of 3 days. How many kilometres does she jog altogether?（答案 6）

## T074

- 本版改动：两种说法：写明所有人每晚都吃早餐、订的是一间房。
- 说法一：Pedro books a room for 4 people for 4 nights at $100 a night. Breakfast costs $11 per person per night, and all of them take it every night. What is the total bill?
- 说法二：A hotel room costs $100 a night, and breakfast is $11 per person for each night. Pedro books one room for 4 nights for 4 people, all of whom have breakfast every morning. How much is the bill in total?
- 解答：
    - The room costs 4*100 = <<4*100=400>>400 dollars.
    - Breakfast costs 4*11*4 = <<4*11*4=176>>176 dollars.
    - The bill is 400+176 = <<400+176=576>>576 dollars.
    - #### 576
- 第 1 个实例（说法一）：Samir books a room for 3 people for 2 nights at $80 a night. Breakfast costs $9 per person per night, and all of them take it every night. What is the total bill?（答案 214）

## T075

- 本版改动：说法二：“holds … per trip” 改为 “carrying … on every trip”。
- 说法一：Samir has 135 boxes to move to a new flat. The van takes 13 boxes per trip. How many boxes are still at the old flat after 4 trips?
- 说法二：A van carrying 13 boxes on every trip is used by Samir to move 135 boxes. After 4 trips, how many boxes have not yet been moved?
- 解答：
    - The trips move 13*4 = <<13*4=52>>52 boxes.
    - The boxes still to move number 135-52 = <<135-52=83>>83.
    - #### 83
- 第 1 个实例（说法一）：Ravi has 90 boxes to move to a new flat. The van takes 11 boxes per trip. How many boxes are still at the old flat after 6 trips?（答案 24）

## T076

- 说法一：At a market stall Felix buys 5 kilograms of potatoes at $3 a kilogram and 3 kilograms of carrots at $5 a kilogram. He pays with a $50 note. How much change does he receive?
- 说法二：Felix pays a market trader with a $50 note. The purchase is 3 kilograms of carrots, priced at $5 per kilogram, and 5 kilograms of potatoes, priced at $3 per kilogram. What change is due?
- 解答：
    - The potatoes cost 5*3 = <<5*3=15>>15 dollars.
    - The carrots cost 3*5 = <<3*5=15>>15 dollars.
    - The change is 50-15-15 = <<50-15-15=20>>20 dollars.
    - #### 20
- 第 1 个实例（说法一）：At a market stall Kofi buys 3 kilograms of potatoes at $2 a kilogram and 2 kilograms of carrots at $4 a kilogram. He pays with a $20 note. How much change does he receive?（答案 6）

## T077

- 说法一：Kira orders 6 pizzas for a class party. Each pizza is cut into 8 slices, and the slices are shared equally among 24 students. How many slices does each student get?
- 说法二：For a class party with 24 students, Kira orders pizza. There are 6 pizzas of 8 slices each, shared out equally. How many slices are there per student?
- 解答：
    - The pizzas have 6*8 = <<6*8=48>>48 slices.
    - Each student gets 48/24 = <<48/24=2>>2 slices.
    - #### 2
- 第 1 个实例（说法一）：Tobias orders 4 pizzas for a class party. Each pizza is cut into 12 slices, and the slices are shared equally among 16 students. How many slices does each student get?（答案 3）

## T078

- 说法一：Tobias prepares 30 posters for a science fair. Each poster needs 5 fresh markers, and markers are sold in packs of 6. How many packs does he need?
- 说法二：Markers come in packs of 6. For a science fair, Tobias makes 30 posters and uses 5 fresh markers on each one. How many packs are required?
- 解答：
    - The posters need 30*5 = <<30*5=150>>150 markers.
    - That is 150/6 = <<150/6=25>>25 packs.
    - #### 25
- 第 1 个实例（说法一）：Julia prepares 15 posters for a science fair. Each poster needs 4 fresh markers, and markers are sold in packs of 10. How many packs does she need?（答案 6）

## T079

- 说法一：Aisha feeds 5 elephants and 8 zebras at a wildlife park. An elephant eats 150 kilograms of fodder a day and a zebra eats 15 kilograms. How many kilograms of fodder are needed each day?
- 说法二：At a wildlife park, each zebra gets 15 kilograms of fodder a day and each elephant gets 150 kilograms. Aisha feeds 8 zebras and 5 elephants. What is the daily amount of fodder in kilograms?
- 解答：
    - The elephants eat 5*150 = <<5*150=750>>750 kilograms a day.
    - The zebras eat 8*15 = <<8*15=120>>120 kilograms a day.
    - Together they need 750+120 = <<750+120=870>>870 kilograms a day.
    - #### 870
- 第 1 个实例（说法一）：Sofia feeds 4 elephants and 11 zebras at a wildlife park. An elephant eats 130 kilograms of fodder a day and a zebra eats 16 kilograms. How many kilograms of fodder are needed each day?（答案 696）

## T080

- 说法一：On one crossing, the ferry that Nikhil captains carries 35 cars and 150 foot passengers. A car pays $13 and a foot passenger pays $4. How much money does the crossing bring in?
- 说法二：Nikhil captains a ferry. A foot passenger pays $4 and a car pays $13. One crossing carries 150 foot passengers and 35 cars. What is the income from that crossing?
- 解答：
    - The cars pay 35*13 = <<35*13=455>>455 dollars.
    - The foot passengers pay 150*4 = <<150*4=600>>600 dollars.
    - The crossing brings in 455+600 = <<455+600=1055>>1055 dollars.
    - #### 1055
- 第 1 个实例（说法一）：On one crossing, the ferry that Hannah captains carries 33 cars and 90 foot passengers. A car pays $17 and a foot passenger pays $3. How much money does the crossing bring in?（答案 831）

## T081

- 说法一：A magazine costs $10 a month, or $90 for a full year paid at once. How much does Victor save in a year by paying for the full year?
- 说法二：Victor can pay $90 at once for a year of a magazine instead of $10 every month. What is the saving over one year?
- 解答：
    - Paying monthly costs 12*10 = <<12*10=120>>120 dollars a year.
    - The saving is 120-90 = <<120-90=30>>30 dollars.
    - #### 30
- 第 1 个实例（说法一）：A magazine costs $6 a month, or $55 for a full year paid at once. How much does Sana save in a year by paying for the full year?（答案 17）

## T082

- 说法一：The coffee cart of Elias sells 34 cups an hour for 9 hours. A cup costs $4, and the day's costs are $190. What is the day's profit?
- 说法二：Elias runs a coffee cart with daily costs of $190. Cups sell at $4 each, and for 9 hours the cart sells 34 cups an hour. How much profit does the day bring?
- 解答：
    - The cart sells 34*9 = <<34*9=306>>306 cups.
    - The sales are 306*4 = <<306*4=1224>>1224 dollars.
    - The profit is 1224-190 = <<1224-190=1034>>1034 dollars.
    - #### 1034
- 第 1 个实例（说法一）：The coffee cart of Tessa sells 24 cups an hour for 8 hours. A cup costs $3, and the day's costs are $220. What is the day's profit?（答案 356）

## T083

- 本版改动：说法二：问句补上单位（米）。
- 说法一：Aisha sews 5 dresses, and each dress takes 2 metres of fabric cut from a bolt of 45 metres. How many metres of fabric are left on the bolt?
- 说法二：A bolt holds 45 metres of fabric. Aisha cuts 2 metres from it for each of 5 dresses. What length of fabric, in metres, remains on the bolt?
- 解答：
    - The dresses take 5*2 = <<5*2=10>>10 metres.
    - The fabric left is 45-10 = <<45-10=35>>35 metres.
    - #### 35
- 第 1 个实例（说法一）：Paula sews 7 dresses, and each dress takes 3 metres of fabric cut from a bolt of 40 metres. How many metres of fabric are left on the bolt?（答案 19）

## T084

- 说法一：The warehouse that Tessa manages receives 6 pallets. Each pallet carries 20 boxes with 10 items in every box. After 150 items are shipped out, how many of these items remain in stock?
- 说法二：Tessa manages a warehouse. A delivery brings 6 pallets of 20 boxes each, and every box contains 10 items. Later 150 of the items are shipped out. How many remain?
- 解答：
    - The pallets carry 6*20 = <<6*20=120>>120 boxes.
    - The boxes contain 120*10 = <<120*10=1200>>1200 items.
    - After shipping there are 1200-150 = <<1200-150=1050>>1050 items.
    - #### 1050
- 第 1 个实例（说法一）：The warehouse that Kenji manages receives 12 pallets. Each pallet carries 28 boxes with 6 items in every box. After 350 items are shipped out, how many of these items remain in stock?（答案 1666）

## T085

- 说法一：The stamp album of Erin has 28 full pages with 18 stamps on each, and 78 loose stamps lie in an envelope. She sells 33 stamps to another collector. How many stamps does she have left?
- 说法二：Erin sells 33 stamps to another collector. Before the sale she had 78 loose stamps in an envelope and an album of 28 full pages, 18 stamps to a page. How many stamps remain?
- 解答：
    - The album holds 28*18 = <<28*18=504>>504 stamps.
    - With the loose ones Erin had 504+78 = <<504+78=582>>582 stamps.
    - After the sale 582-33 = <<582-33=549>>549 stamps are left.
    - #### 549
- 第 1 个实例（说法一）：The stamp album of Chloe has 20 full pages with 24 stamps on each, and 21 loose stamps lie in an envelope. She sells 30 stamps to another collector. How many stamps does she have left?（答案 471）

## T086

- 说法一：Tariq must work through 480 practice questions. He does 14 questions on each of the 5 weekdays and 25 questions on each of the 2 weekend days. How many weeks does it take?
- 说法二：Practice questions are done by Tariq at a rate of 25 on each of the 2 weekend days and 14 on each of the 5 weekdays. There are 480 questions in all. After how many weeks are they finished?
- 解答：
    - On the weekdays Tariq does 5*14 = <<5*14=70>>70 questions.
    - On the weekend he does 2*25 = <<2*25=50>>50 questions.
    - Each week that is 70+50 = <<70+50=120>>120 questions.
    - The questions take 480/120 = <<480/120=4>>4 weeks.
    - #### 4
- 第 1 个实例（说法一）：Quentin must work through 560 practice questions. He does 8 questions on each of the 5 weekdays and 15 questions on each of the 2 weekend days. How many weeks does it take?（答案 8）

## T087

- 说法一：A food bank coordinated by Tessa needs 950 volunteer hours this season. So far 7 volunteers have each worked 4 hours a week for 4 weeks. How many hours are still needed?
- 说法二：Tessa coordinates a food bank. For 4 weeks, 7 volunteers have put in 4 hours a week each. The season's target is 950 volunteer hours. How many more hours are required?
- 解答：
    - Each week the volunteers work 7*4 = <<7*4=28>>28 hours.
    - So far that is 28*4 = <<28*4=112>>112 hours.
    - The hours still needed are 950-112 = <<950-112=838>>838.
    - #### 838
- 第 1 个实例（说法一）：A food bank coordinated by Lena needs 1200 volunteer hours this season. So far 9 volunteers have each worked 6 hours a week for 8 weeks. How many hours are still needed?（答案 768）

## T088

- 说法一：In a charity run organised by Gemma, 17 runners each cover 8 kilometres. A sponsor gives $4 for every kilometre run. How much does the sponsor give?
- 说法二：Gemma organises a charity run with a sponsor who pays $4 per kilometre. There are 17 runners, and each of them runs 8 kilometres. What is the sponsor's total contribution?
- 解答：
    - The runners cover 17*8 = <<17*8=136>>136 kilometres.
    - The sponsor gives 136*4 = <<136*4=544>>544 dollars.
    - #### 544
- 第 1 个实例（说法一）：In a charity run organised by Otto, 23 runners each cover 10 kilometres. A sponsor gives $2 for every kilometre run. How much does the sponsor give?（答案 460）

## T089

- 说法一：Andre shares a flat with others, 3 people in all. The monthly rent is $1080 and the utilities are $240. They split everything equally. How much does each person pay a month?
- 说法二：A flat is shared by 3 people, including Andre. Utilities come to $240 a month and the rent to $1080. With all costs divided equally, what is one person's monthly share?
- 解答：
    - The monthly costs are 1080+240 = <<1080+240=1320>>1320 dollars.
    - Each person pays 1320/3 = <<1320/3=440>>440 dollars.
    - #### 440
- 第 1 个实例（说法一）：Opal shares a flat with others, 5 people in all. The monthly rent is $1620 and the utilities are $180. They split everything equally. How much does each person pay a month?（答案 360）

## T090

- 本版改动：说法二：问句改为正常语序。
- 说法一：A hose delivers 19 litres of water a minute, and Mateo waters the lawn for 20 minutes. How many watering cans of 10 litres would hold the same amount of water?
- 说法二：Mateo waters the lawn for 20 minutes with a hose that gives 19 litres a minute. How many 10-litre watering cans would that amount of water fill?
- 解答：
    - The hose delivers 19*20 = <<19*20=380>>380 litres.
    - That equals 380/10 = <<380/10=38>>38 watering cans.
    - #### 38
- 第 1 个实例（说法一）：A hose delivers 18 litres of water a minute, and Erin waters the lawn for 30 minutes. How many watering cans of 15 litres would hold the same amount of water?（答案 36）

## T091

- 说法一：Gemma and Arjun work on a jigsaw puzzle of 2400 pieces. Every evening Gemma places 100 pieces and Arjun places 50 pieces. How many evenings do they need to finish the puzzle?
- 说法二：A jigsaw puzzle has 2400 pieces. Working together each evening, Arjun fits 50 pieces while Gemma fits 100. After how many evenings is the puzzle complete?
- 解答：
    - Together they place 100+50 = <<100+50=150>>150 pieces an evening.
    - The puzzle takes 2400/150 = <<2400/150=16>>16 evenings.
    - #### 16
- 第 1 个实例（说法一）：Andre and Clara work on a jigsaw puzzle of 3000 pieces. Every evening Andre places 80 pieces and Clara places 40 pieces. How many evenings do they need to finish the puzzle?（答案 25）

## T092

- 说法一：A workshop supervised by Leon makes 50 wooden toy cars an hour. It runs 3 shifts of 8 hours a day, and 15 of the day's cars fail inspection. How many good cars are made in a day?
- 说法二：Leon supervises a workshop that runs 3 shifts a day, each 8 hours long, and turns out 50 wooden toy cars an hour. Inspection rejects 15 cars a day. What is the daily number of good cars?
- 解答：
    - The workshop runs 8*3 = <<8*3=24>>24 hours a day.
    - It makes 50*24 = <<50*24=1200>>1200 cars a day.
    - The good cars number 1200-15 = <<1200-15=1185>>1185.
    - #### 1185
- 第 1 个实例（说法一）：A workshop supervised by Ivy makes 70 wooden toy cars an hour. It runs 2 shifts of 6 hours a day, and 30 of the day's cars fail inspection. How many good cars are made in a day?（答案 810）

## T093

- 本版改动：说法一：写明每桌坐满。
- 说法一：Stefan plans a wedding dinner for 96 guests at tables that seat 6, with every seat taken. Every table gets a flower centrepiece costing $25. How much do the centrepieces cost?
- 说法二：Flower centrepieces at $25 each go on every table at a wedding dinner planned by Stefan. The 96 guests sit at tables of 6. What is the total cost of the centrepieces?
- 解答：
    - The dinner needs 96/6 = <<96/6=16>>16 tables.
    - The centrepieces cost 16*25 = <<16*25=400>>400 dollars.
    - #### 400
- 第 1 个实例（说法一）：Kenji plans a wedding dinner for 72 guests at tables that seat 8, with every seat taken. Every table gets a flower centrepiece costing $20. How much do the centrepieces cost?（答案 180）

## T094

- 说法一：On a road trip Mei passes 4 toll gates that charge $7 each and uses 35 litres of fuel at $2 a litre. How much does the trip cost in tolls and fuel?
- 说法二：Mei takes a road trip that burns 35 litres of fuel, bought at $2 per litre, and goes through 4 toll gates at $7 per gate. What do fuel and tolls cost together?
- 解答：
    - The tolls cost 4*7 = <<4*7=28>>28 dollars.
    - The fuel costs 35*2 = <<35*2=70>>70 dollars.
    - Together they cost 28+70 = <<28+70=98>>98 dollars.
    - #### 98
- 第 1 个实例（说法一）：On a road trip Naomi passes 3 toll gates that charge $4 each and uses 60 litres of fuel at $3 a litre. How much does the trip cost in tolls and fuel?（答案 192）

## T095

- 说法一：Caleb makes 20 bracelets for a craft fair, with 35 beads on each. Beads are sold in packs of 50. How many packs does he use?
- 说法二：Packs of 50 beads supply Caleb, who strings 35 beads onto each of 20 bracelets for a craft fair. How many packs are used up?
- 解答：
    - The bracelets need 20*35 = <<20*35=700>>700 beads.
    - That is 700/50 = <<700/50=14>>14 packs.
    - #### 14
- 第 1 个实例（说法一）：Jade makes 10 bracelets for a craft fair, with 30 beads on each. Beads are sold in packs of 100. How many packs does she use?（答案 3）

## T096

- 本版改动：两种说法：写明每天学、所问的是新学的词；解答第 3 步的措辞随之改动。
- 说法一：Lucas learns 11 new words on each of the 7 days of a week but forgets 23 of them by the end of each week. How many of the new words does he still know after 7 weeks?
- 说法二：By the end of each week Lucas has forgotten 23 of the words learned in it, although he studies 11 new words on every one of its 7 days. How many newly learned words are still remembered after 7 weeks?
- 解答：
    - Each week Lucas learns 7*11 = <<7*11=77>>77 words.
    - After forgetting some, 77-23 = <<77-23=54>>54 words stay each week.
    - After the weeks he still knows 54*7 = <<54*7=378>>378 of the new words.
    - #### 378
- 第 1 个实例（说法一）：Fatima learns 15 new words on each of the 7 days of a week but forgets 17 of them by the end of each week. How many of the new words does she still know after 5 weeks?（答案 440）

## T097

- 说法一：A choir directed by Dario has 22 members, and each needs a robe made from 3 metres of cloth. The cloth costs $10 a metre, and sewing all the robes costs $200. How much does the choir pay for the robes in all?
- 说法二：Dario directs a choir that orders robes for its 22 members. Sewing them all costs $200; each robe takes 3 metres of cloth at $10 per metre. How much do the robes cost in total?
- 解答：
    - The robes need 22*3 = <<22*3=66>>66 metres of cloth.
    - The cloth costs 66*10 = <<66*10=660>>660 dollars.
    - With the sewing the robes cost 660+200 = <<660+200=860>>860 dollars.
    - #### 860
- 第 1 个实例（说法一）：A choir directed by Bruno has 39 members, and each needs a robe made from 4 metres of cloth. The cloth costs $7 a metre, and sewing all the robes costs $180. How much does the choir pay for the robes in all?（答案 1272）

## T098

- 说法一：A cable car operated by Nina has 16 cabins, and each cabin carries 7 people. Every cabin makes 5 trips up the mountain an hour. How many people can go up in 3 hours?
- 说法二：Nina operates a cable car on which each of the 16 cabins makes 5 trips up the mountain per hour, carrying 7 people a trip. What is the number of people that can be taken up in 3 hours?
- 解答：
    - One round of all cabins carries 16*7 = <<16*7=112>>112 people.
    - In an hour that is 112*5 = <<112*5=560>>560 people.
    - In the given time it is 560*3 = <<560*3=1680>>1680 people.
    - #### 1680
- 第 1 个实例（说法一）：A cable car operated by Dana has 12 cabins, and each cabin carries 8 people. Every cabin makes 4 trips up the mountain an hour. How many people can go up in 2 hours?（答案 768）

## T099

- 说法一：Each week of winter Elias shovels 4 driveways for $14 each and spends $7 on road salt. How much money does he have from this work after 3 weeks?
- 说法二：Elias earns $14 per driveway shovelling snow and clears 4 driveways a week. Road salt costs him $7 a week. After 3 weeks, how much is left from the earnings?
- 解答：
    - Each week Elias earns 4*14 = <<4*14=56>>56 dollars.
    - After the salt he keeps 56-7 = <<56-7=49>>49 dollars a week.
    - After the weeks he has 49*3 = <<49*3=147>>147 dollars.
    - #### 147
- 第 1 个实例（说法一）：Each week of winter Kofi shovels 8 driveways for $18 each and spends $8 on road salt. How much money does he have from this work after 5 weeks?（答案 680）

## T100

- 说法一：The office that Bruno manages has to print 1800 pages. One ink cartridge lasts for 300 pages and costs $22. How much does the ink for the job cost?
- 说法二：An ink cartridge costing $22 prints 300 pages. Bruno manages an office with a print job of 1800 pages. What is the cost of the ink needed?
- 解答：
    - The job needs 1800/300 = <<1800/300=6>>6 cartridges.
    - The ink costs 6*22 = <<6*22=132>>132 dollars.
    - #### 132
- 第 1 个实例（说法一）：The office that Lucy manages has to print 2400 pages. One ink cartridge lasts for 400 pages and costs $24. How much does the ink for the job cost?（答案 144）
