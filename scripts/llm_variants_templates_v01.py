"""Problem templates of the language-model variants study (E9), written for this study on 2026-11-27 (draft; frozen with the
design of the calculation without training).

A template is a grade-school arithmetic word problem with slots for the names of one or two persons and for integers. It
holds two wordings of the question (q1 and q2: the same persons, numbers and question in other words and another order)
and a worked solution in the format of GSM8K: one sentence per step with the calculation written as
`expression = <<expression=value>>value`, and a last line `#### answer`. No template is taken or adapted from an existing
benchmark item; scripts/check_llm_variants_templates_v01.py compares the questions with every GSM8K problem.

In a solution step, `[expression=name]` computes `name` from the integers of the instance and from earlier names and is
rendered as above. Every computed value must be a positive integer (a division must be exact); a draw of the integers that
violates this, or a condition listed under `ok`, is discarded and drawn again. The answer is the last computed value.

instance(number, k) is the k-th instance of a template: names and integers are drawn with
numpy.random.default_rng(SeedSequence([MASTER_SEED, number, k, attempt])), attempt = 0, 1, ... until a draw is valid, and for
k > 0 until its names differ from those of instance k - 1, its answer differs from the answer of instance k - 1, each of
its integers differs from the integer of the same slot of instance k - 1 and its integers together differ from those of
every earlier instance. Instances 0 and 1 of a template are therefore two problems of the same template with other names,
another value in every number slot and another answer; the two wordings of one instance are the same problem said
differently.
"""
import ast
import hashlib
import operator
import re
from fractions import Fraction

import numpy as np

MASTER_SEED_STRING = 'llm_variants_precheck_v01|own_templates|2026-11-27'
MASTER_SEED = int(hashlib.sha256(MASTER_SEED_STRING.encode()).hexdigest()[:8], 16)
MAX_ATTEMPTS = 20000

FEMALE = ['Maya', 'Elena', 'Priya', 'Hannah', 'Aisha', 'Sofia', 'Grace', 'Nora', 'Lucy', 'Fatima', 'Chloe', 'Ingrid', 'Mei',
          'Zara', 'Olivia', 'Amara', 'Leila', 'Rosa', 'Freya', 'Tessa', 'Ivy', 'Clara', 'Naomi', 'Sana', 'Julia', 'Anika',
          'Bella', 'Dana', 'Erin', 'Farah', 'Gemma', 'Heidi', 'Irene', 'Jade', 'Kira', 'Lena', 'Mira', 'Nina', 'Opal', 'Paula']
MALE = ['Omar', 'Liam', 'Mateo', 'Arjun', 'Felix', 'Daniel', 'Kofi', 'Jonas', 'Hugo', 'Ravi', 'Ethan', 'Samir', 'Lucas',
        'Tobias', 'Andre', 'Malik', 'Oscar', 'Pavel', 'Kenji', 'Victor', 'Aaron', 'Bruno', 'Caleb', 'Dario', 'Elias', 'Finn',
        'Gavin', 'Hamid', 'Ivan', 'Jamal', 'Karl', 'Leon', 'Marco', 'Nikhil', 'Otto', 'Pedro', 'Quentin', 'Rafael', 'Stefan',
        'Tariq']
PRONOUNS = dict(f=dict(he='she', He='She', his='her', His='Her', him='her'),
                m=dict(he='he', He='He', his='his', His='His', him='him'))
PERSONS = ('p', 'q')

# number, persons, integers (name: (low, high), (low, high, step) or a list), conditions, wording 1, wording 2, solution steps
TEMPLATES = [
    (1, 1, dict(a=(3, 9), b=(6, 12), c=(4, 15)), [],
     '{p} buys {a} boxes of pencils for the art club. Each box holds {b} pencils. {He} gives {c} pencils to a new member. How many pencils does {p} have left?',
     'Each box of pencils for the art club holds {b} pencils, and {p} buys {a} boxes. After {he} hands {c} pencils to a new member, how many pencils does {p} still have?',
     ['The boxes hold [a*b=t1] pencils in total.', 'After giving some away, {p} has [t1-c=t2] pencils left.']),
    (2, 1, dict(a=(4, 9), b=(8, 15), c=(12, 30)), [],
     '{p} bakes {a} trays of muffins in the morning, with {b} muffins on each tray. By noon, {c} muffins have been sold. How many muffins are still unsold?',
     'By noon, {c} of the muffins that {p} baked in the morning have been sold. {He} baked {a} trays, and every tray carried {b} muffins. How many muffins remain unsold?',
     ['{p} baked [a*b=t1] muffins.', 'The number still unsold is [t1-c=t2].']),
    (3, 1, dict(a=(5, 12), b=(20, 45), c=(15, 60)), [],
     'The reading room that {p} looks after has {a} shelves, and there are {b} books on every shelf. Another {c} books are waiting on a cart. How many books are in the reading room in total?',
     '{p} looks after a reading room where {c} books are waiting on a cart. The room also has {a} shelves with {b} books on each. In total, how many books are in the room?',
     ['The shelves hold [a*b=t1] books.', 'With the cart, the room has [t1+c=t2] books.']),
    (4, 1, dict(a=(4, 12), b=(4, 6), c=(2, 4), d=[6, 12]), [],
     '{p} keeps {a} hens, and each hen lays {b} eggs a week. {He} packs all the eggs from {c} weeks into cartons that hold {d} eggs each. How many cartons does {p} fill?',
     'Cartons that hold {d} eggs each are what {p} uses for packing. {He} has {a} hens, each laying {b} eggs a week, and packs everything laid over {c} weeks. How many cartons get filled?',
     ['Each week the hens lay [a*b=t1] eggs.', 'Over the whole period that is [t1*c=t2] eggs.', 'The number of cartons filled is [t2/d=t3].']),
    (5, 1, dict(a=(4, 9), b=(6, 14), c=(3, 12), d=(2, 10)), [],
     '{p} plants {a} rows of tomato seedlings with {b} seedlings in each row. A cold night kills {c} of them, and {he} later plants {d} new ones. How many tomato seedlings are growing now?',
     'After a cold night killed {c} tomato seedlings, {p} planted {d} new ones. {He} had started with {a} rows of {b} seedlings each. How many seedlings are growing now?',
     ['{p} planted [a*b=t1] seedlings at first.', 'After the cold night [t1-c=t2] were left.', 'With the new ones there are [t2+d=t3] seedlings.']),
    (6, 1, dict(a=(18, 32), b=(4, 9), c=(2, 4), d=(10, 15)), [],
     '{p} organises a class trip for {a} students and {c} teachers. A student ticket costs ${b} and a teacher ticket costs ${d}. How much do all the tickets cost together?',
     'For a class trip, {p} needs tickets for {c} teachers at ${d} each and for {a} students at ${b} each. What is the total cost of the tickets?',
     ['The student tickets cost [a*b=t1] dollars.', 'The teacher tickets cost [c*d=t2] dollars.', 'Together the tickets cost [t1+t2=t3] dollars.']),
    (7, 1, dict(a=(12, 20), b=(2, 4), c=(8, 11), d=(2, 3)), [],
     '{p} cycles for {b} hours at {a} kilometres per hour and then, into the wind, for {d} hours at {c} kilometres per hour. How many kilometres does {he} cycle in total?',
     'On a windy day {p} first rides for {b} hours at a speed of {a} kilometres per hour, and after that for {d} more hours against the wind at {c} kilometres per hour. What total distance, in kilometres, does {he} cover?',
     ['The first part is [a*b=t1] kilometres.', 'The second part is [c*d=t2] kilometres.', 'In total {p} cycles [t1+t2=t3] kilometres.']),
    (8, 1, dict(a=(120, 300, 10), b=(35, 60, 5), c=[5, 10, 15, 20], d=(25, 30, 5)), ['c != d'],
     '{p} is saving for a telescope priced at ${a}. {He} has ${b} in a jar, and an aunt adds ${d} as a gift. The rest will come from ${c} of pocket money each week. How many weeks of pocket money are needed?',
     'A telescope priced at ${a} is what {p} is saving for. Each week brings ${c} of pocket money. An aunt gives ${d}, and ${b} is in a jar already. For how many weeks must the pocket money be saved?',
     ['With the gift {p} has [b+d=t1] dollars.', '{He} still needs [a-t1=t2] dollars.', 'That takes [t2/c=t3] weeks of pocket money.']),
    (9, 1, dict(a=(11, 18), b=(4, 8), c=(3, 6), d=(15, 40)), [],
     '{p} works {c} days at a market stall, {b} hours each day, for ${a} an hour. Out of the pay {he} spends ${d} on a rail pass. How much of the pay is left?',
     'A market stall pays {p} ${a} an hour. {He} works there {b} hours a day for {c} days and then buys a rail pass for ${d} from the pay. How much money remains?',
     ['{p} works [b*c=t1] hours.', 'The pay is [t1*a=t2] dollars.', 'After the rail pass [t2-d=t3] dollars are left.']),
    (10, 1, dict(a=(3, 6), b=(30, 60, 5), c=[10, 15]), [],
     '{p} is painting {a} rooms. Each room has {b} square metres of wall, and one tin of paint covers {c} square metres. How many tins does {he} need?',
     'One tin of paint covers {c} square metres. {p} has {a} rooms to paint, each with {b} square metres of wall. How many tins are needed for the job?',
     ['The walls measure [a*b=t1] square metres in total.', 'The number of tins needed is [t1/c=t2].']),
    (11, 1, dict(a=(3, 6), b=(2, 5), c=(8, 14), d=(2, 4)), ['a != b'],
     '{p} tiles a hallway that is {a} metres long and {b} metres wide. Every square metre takes {c} tiles, and a tile costs ${d}. How much do the tiles cost?',
     'Tiles at ${d} apiece are laid by {p} in a hallway measuring {a} metres by {b} metres. Each square metre needs {c} tiles. What do the tiles cost altogether?',
     ['The hallway is [a*b=t1] square metres.', 'It needs [t1*c=t2] tiles.', 'The tiles cost [t2*d=t3] dollars.']),
    (12, 1, dict(a=(240, 480, 20), b=(15, 30, 5), c=(4, 8), d=[10, 20]), ['b != d'],
     '{p} is reading a novel of {a} pages. For {c} days {he} reads {b} pages a day, and after that {d} pages a day. How many more days does {he} need to finish the novel?',
     'A novel has {a} pages. During the first {c} days {p} gets through {b} pages daily; from then on the pace is {d} pages daily. How many further days does the rest of the novel take?',
     ['In the first days {p} reads [b*c=t1] pages.', 'That leaves [a-t1=t2] pages.', 'At the new pace this takes [t2/d=t3] more days.']),
    (13, 2, dict(a=(8, 14), b=(3, 9), c=(2, 6)), [],
     '{p} is {a} years old, and {q} is {b} years older than {p}. What will their combined age be in {c} years?',
     '{q} is {b} years older than {p}, who is {a} years old now. In {c} years, what will their two ages add up to?',
     ['{q} is [a+b=t1] years old now.', 'Their ages now add up to [a+t1=t2].', 'By then each of the two is older, so the sum is [t2+2*c=t3].']),
    (14, 2, dict(a=(12, 30), b=[2, 3], c=(5, 20)), [],
     '{p} has {a} stamps. {q} has {b} times as many stamps as {p}, and their cousin has {c} stamps. How many stamps do the three of them have together?',
     'A cousin of {p} and {q} owns {c} stamps. {p} owns {a}, and {q} owns {b} times as many as {p}. What is the total number of stamps the three own?',
     ['{q} has [a*b=t1] stamps.', 'Together they have [a+t1+c=t2] stamps.']),
    (15, 1, dict(a=(40, 200, 20), b=[10, 20, 25, 30, 40, 50]), [],
     'A winter coat is priced at ${a}. {p} has a voucher for {b}% off. How much does {he} pay for the coat?',
     '{p} uses a voucher that takes {b}% off the price of a winter coat. The coat is marked at ${a}. What does {he} pay?',
     ['The voucher takes off [a*b/100=t1] dollars.', '{p} pays [a-t1=t2] dollars.']),
    (16, 1, dict(a=(24, 96, 12), b=[2, 3, 4], c=(2, 6)), [],
     '{p} cuts a tray of fudge into {a} pieces and divides them into {b} equal shares. One share is eaten by guests, and {c} more pieces go to a neighbour. How many pieces are left?',
     'A tray of fudge is cut into {a} pieces by {p}. The pieces are split into {b} equal shares, of which guests eat one. A neighbour then receives {c} pieces. How many pieces remain?',
     ['One share is [a/b=t1] pieces.', 'After the guests there are [a-t1=t2] pieces.', "After the neighbour's pieces [t2-c=t3] are left."]),
    (17, 1, dict(a=(60, 95), b=(60, 95), c=(60, 95)), ['a != b', 'b != c', 'a != c'],
     '{p} scores {a}, {b} and {c} points in three rounds of a quiz. What is {his} average score per round?',
     'In a quiz with three rounds, the scores of {p} are {a}, {b} and {c} points. What is the mean number of points per round?',
     ['The three scores add up to [a+b+c=t1].', 'The average is [t1/3=t2] points.']),
    (18, 1, dict(a=(2, 5), b=(3, 6), c=(2, 6), d=(1, 3), e=[40, 50]), [],
     '{p} buys {a} notebooks at ${b} each and {c} pens at ${d} each. {He} pays with ${e}. How much change does {he} get?',
     'At the stationery shop {p} hands over ${e}. The purchase is {c} pens costing ${d} each and {a} notebooks costing ${b} each. How much money comes back as change?',
     ['The notebooks cost [a*b=t1] dollars.', 'The pens cost [c*d=t2] dollars.', 'The change is [e-t1-t2=t3] dollars.']),
    (19, 1, dict(a=(120, 480, 40), b=[8, 10], c=(2, 3)), [],
     '{p} drives {a} kilometres to visit relatives. The car goes {b} kilometres on one litre of fuel, and fuel costs ${c} a litre. How much does the fuel for the drive cost?',
     'Fuel costs ${c} a litre, and the car of {p} travels {b} kilometres per litre. {He} makes a drive of {a} kilometres to see relatives. What is the fuel bill for the drive?',
     ['The drive uses [a/b=t1] litres of fuel.', 'The fuel costs [t1*c=t2] dollars.']),
    (20, 1, dict(a=(2, 4), b=(5, 9), c=(3, 9)), [],
     'A batch of flatbread needs {a} cups of flour. {p} wants to bake {b} batches and has {c} cups of flour at home. How many more cups of flour must {he} buy?',
     '{p} has {c} cups of flour at home and plans {b} batches of flatbread, each needing {a} cups. How many cups of flour are still missing?',
     ['The batches need [a*b=t1] cups of flour.', '{p} must buy [t1-c=t2] more cups.']),
    (21, 2, dict(a=(20, 60), b=(3, 6), c=(5, 10), d=(8, 25)), [],
     '{p} has {a} stickers. {He} buys {b} packs with {c} stickers in each and then gives {d} stickers to {q}. How many stickers does {p} have now?',
     'After buying {b} packs of {c} stickers each, {p} gives {q} {d} stickers. Before the purchase {p} owned {a} stickers. How many does {p} own now?',
     ['The packs contain [b*c=t1] stickers.', 'Then {p} has [a+t1=t2] stickers.', 'After the gift {p} has [t2-d=t3] stickers.']),
    (22, 2, dict(a=(18, 40), b=(14, 36), c=[2, 3, 4]), ['a != b'],
     '{p} brings {a} marbles and {q} brings {b} marbles. They pool the marbles and share them equally among {c} teams. How many marbles does each team get?',
     'For a game, {c} teams share a pool of marbles equally. The pool is made of {a} marbles from {p} and {b} marbles from {q}. How many marbles go to each team?',
     ['The pool has [a+b=t1] marbles.', 'Each team gets [t1/c=t2] marbles.']),
    (23, 1, dict(a=(3, 6), b=(2, 5), c=(2, 4), d=(1, 5)), [],
     '{p} catches {a} fish an hour for {b} hours and releases {d} of them. Each fish that {he} keeps weighs {c} kilograms. How many kilograms of fish does {p} take home?',
     'On a fishing trip lasting {b} hours, {p} lands {a} fish every hour. {He} lets {d} fish go, and the rest weigh {c} kilograms each. What weight of fish, in kilograms, goes home with {him}?',
     ['{p} catches [a*b=t1] fish.', '{He} keeps [t1-d=t2] fish.', 'They weigh [t2*c=t3] kilograms.']),
    (24, 1, dict(a=(120, 300, 20), b=(40, 100, 20), c=[10, 20]), [],
     'A scarf needs {a} rows of knitting. {p} has finished {b} rows and knits {c} rows every evening. How many evenings until the scarf is done?',
     '{p} knits {c} rows of a scarf every evening. So far {b} rows are finished, and the whole scarf takes {a} rows. How many more evenings of knitting are needed?',
     ['There are [a-b=t1] rows still to knit.', 'That takes [t1/c=t2] evenings.']),
    (25, 1, dict(a=(18, 40), b=(6, 12), c=(25, 60)), [],
     'At a fundraiser organised by {p}, volunteers wash {a} cars and charge ${b} per car. Soap and sponges cost ${c}. How much money does the fundraiser make after paying for the supplies?',
     '{p} organises a car wash to raise funds. Supplies such as soap and sponges cost ${c}. The volunteers charge ${b} a car and wash {a} cars. How much money is left once the supplies are paid for?',
     ['The car wash takes in [a*b=t1] dollars.', 'After the supplies it makes [t1-c=t2] dollars.']),
    (26, 1, dict(a=(30, 70), b=(2, 4), c=(12, 25), d=(5, 11)), [],
     '{p} sells {a} cups of lemonade at ${b} a cup. The lemons cost ${c} and the sugar cost ${d}. What is the profit?',
     'For a lemonade stand, {p} spends ${c} on lemons and ${d} on sugar. {He} then sells {a} cups for ${b} each. How much profit is made?',
     ['The sales bring in [a*b=t1] dollars.', 'The ingredients cost [c+d=t2] dollars.', 'The profit is [t1-t2=t3] dollars.']),
    (27, 1, dict(a=(3, 7), b=(9, 16), c=(5, 8)), [],
     '{p} picks {a} paperbacks that cost ${b} each. At the till {he} uses a coupon worth ${c}. How much does {he} pay?',
     'A coupon worth ${c} is applied when {p} pays for {a} paperbacks. Each paperback costs ${b}. What is the amount due?',
     ['The paperbacks cost [a*b=t1] dollars.', 'With the coupon {p} pays [t1-c=t2] dollars.']),
    (28, 1, dict(a=(6, 15), b=(2, 3), c=[7, 14, 21], d=[21, 42]), [],
     'A shelter where {p} volunteers has {a} dogs. Each dog eats {b} cups of dry food a day, and a bag holds {d} cups. How many bags are used in {c} days?',
     '{p} volunteers at a shelter that feeds {a} dogs. A bag of dry food holds {d} cups, and every dog gets {b} cups a day. Over {c} days, how many bags does the shelter go through?',
     ['The dogs eat [a*b=t1] cups a day.', 'Over the period that is [t1*c=t2] cups.', 'This equals [t2/d=t3] bags.']),
    (29, 1, dict(a=(6, 12), b=(40, 90, 10), c=(10, 30, 10), d=[10, 20]), ['c != d'],
     '{p} picks apples from {a} trees and gets {b} apples from each tree. Of all the apples picked, {c} are spoiled and thrown away. The rest are packed {d} to a crate. How many crates are filled?',
     'Each of the {a} apple trees that {p} picks gives {b} apples. After {c} spoiled apples are thrown away, the remaining ones go into crates of {d}. How many crates does that fill?',
     ['{p} picks [a*b=t1] apples.', 'The good apples number [t1-c=t2].', 'They fill [t2/d=t3] crates.']),
    (30, 1, dict(a=(8, 20), b=(2, 5), c=(3, 6)), ['b != c'],
     '{p} sends {a} parcels that weigh {b} kilograms each. The courier charges ${c} per kilogram. How much does {p} pay for shipping?',
     'A courier charges ${c} for every kilogram. {p} ships {a} parcels, each weighing {b} kilograms. What is the shipping cost?',
     ['The parcels weigh [a*b=t1] kilograms together.', 'Shipping costs [t1*c=t2] dollars.']),
    (31, 1, dict(a=(12, 25), b=(14, 24), c=(20, 60), d=(8, 15)), [],
     'A hall has {a} rows of {b} seats. For the concert that {p} attends, tickets cost ${d} each and all but {c} of the seats are sold. How much money do the tickets bring in?',
     '{p} goes to a concert where every ticket costs ${d}. The hall has {a} rows with {b} seats in each, and {c} seats stay unsold. What is the income from the tickets?',
     ['The hall has [a*b=t1] seats.', 'The seats sold number [t1-c=t2].', 'The tickets bring in [t2*d=t3] dollars.']),
    (32, 1, dict(a=(12, 24), b=[25, 50], c=(3, 6)), [],
     '{p} swims {a} lengths a day in a pool that is {b} metres long. How many metres does {he} swim in {c} days?',
     'The pool where {p} trains is {b} metres long, and {he} completes {a} lengths each day. Over {c} days, what distance in metres does {he} swim?',
     ['Each day {p} swims [a*b=t1] metres.', 'Over the days that is [t1*c=t2] metres.']),
    (33, 1, dict(a=(40, 70), b=(10, 18), c=(8, 16), d=[2, 3]), ['b != c'],
     '{p} sets out on a trail of {a} kilometres. {He} walks {b} kilometres on the first day and {c} kilometres on the second day, and wants to cover the rest in {d} days of equal distance. How many kilometres must {he} walk on each of those days?',
     'A trail is {a} kilometres long. After walking {b} kilometres on day one and {c} kilometres on day two, {p} plans to split the remainder evenly over {d} more days. How many kilometres are walked on each of them?',
     ['After two days {p} has walked [b+c=t1] kilometres.', 'The rest of the trail is [a-t1=t2] kilometres.', 'On each remaining day {p} walks [t2/d=t3] kilometres.']),
    (34, 1, dict(a=(60, 110, 10), b=(2, 4), c=(460, 620, 20)), [],
     'A train that {p} takes travels at {a} kilometres per hour. The whole journey is {c} kilometres. How many kilometres remain after {b} hours?',
     '{p} is on a train journey of {c} kilometres. The train keeps a speed of {a} kilometres per hour. After {b} hours of travel, how far, in kilometres, is there still to go?',
     ['In that time the train covers [a*b=t1] kilometres.', 'The distance still to go is [c-t1=t2] kilometres.']),
    (35, 1, dict(a=(15, 35), b=(6, 12), c=(40, 75, 5)), [],
     '{p} signs up for a phone plan that costs ${a} a month and has a one-time activation fee of ${c}. How much does {he} pay in the first {b} months?',
     'A phone plan has an activation fee of ${c}, paid once, and a monthly price of ${a}. What does {p} pay in total over the first {b} months?',
     ['The monthly payments come to [a*b=t1] dollars.', 'With the activation fee the total is [t1+c=t2] dollars.']),
    (36, 2, dict(a=(30, 60, 2), b=(4, 10)), [],
     '{p} and {q} book {b} sessions with a trainer who charges ${a} per session. They split the cost equally. How much does each of them pay?',
     'A trainer charges ${a} a session. {p} books {b} sessions together with {q}, and the two share the bill evenly. What is the share of each?',
     ['The sessions cost [a*b=t1] dollars.', 'Each of them pays [t1/2=t2] dollars.']),
    (37, 1, dict(a=(20, 40, 5), b=(6, 12), c=(500, 900, 50)), [],
     '{p} needs {c} flyers for a street fair. The printer produces {a} flyers a minute. How many flyers are still missing after {b} minutes of printing?',
     'A printer turns out {a} flyers every minute. {p} lets it run for {b} minutes, but the street fair needs {c} flyers. How many more flyers have to be printed?',
     ['In that time the printer makes [a*b=t1] flyers.', 'The number still missing is [c-t1=t2].']),
    (38, 1, dict(a=(24, 60, 6), b=[2, 3], c=(4, 7)), [],
     '{p} presses {a} litres of apple juice and fills jugs that hold {b} litres each. Every jug sells for ${c}. How much money does {he} get if all the jugs are sold?',
     'Jugs holding {b} litres each are filled from the {a} litres of apple juice that {p} presses. If each jug is sold for ${c}, what is the total income?',
     ['The juice fills [a/b=t1] jugs.', 'Selling them brings in [t1*c=t2] dollars.']),
    (39, 1, dict(a=(8, 20), b=(5, 12), c=(2, 4)), ['a != b'],
     '{p} leads {a} volunteers. Each volunteer plants {b} young trees a day. How many trees do the volunteers plant in {c} days?',
     'Over {c} days, a group of {a} volunteers led by {p} plants young trees. Every volunteer manages to plant {b} trees per day. How many trees does the group plant?',
     ['Each day the group plants [a*b=t1] trees.', 'Over the days that is [t1*c=t2] trees.']),
    (40, 1, dict(a=(4, 9), b=(12, 24), c=(6, 15), d=(7, 12)), [],
     '{p} harvests {b} jars of honey from each of {a} hives. {He} keeps {c} jars for the family and sells the rest at ${d} a jar. How much does {he} earn?',
     'Honey from {a} hives fills {b} jars per hive for {p}. The family keeps {c} jars, and the others are sold for ${d} each. What does the sale bring in?',
     ['The hives give [a*b=t1] jars.', '{p} sells [t1-c=t2] jars.', 'The earnings are [t2*d=t3] dollars.']),
    (41, 1, dict(a=(2, 8), b=[125, 200, 250, 500], c=(3, 6)), [],
     '{p} melts {a} kilograms of wax to make candles. Each candle takes {b} grams of wax and sells for ${c}. How much are all the candles worth?',
     'Candles that sell for ${c} each need {b} grams of wax apiece. {p} has {a} kilograms of wax and turns all of it into candles. What is their total value?',
     ['The wax weighs [a*1000=t1] grams.', 'That makes [t1/b=t2] candles.', 'They are worth [t2*c=t3] dollars.']),
    (42, 1, dict(a=(5, 12), b=(15, 30, 5), c=(6, 14), d=(4, 8)), ['a != c'],
     'In one week {p} does {a} bike repairs at ${b} each and also sells {c} inner tubes at ${d} each. How much money does {he} take in that week?',
     "{p} runs a bike workshop. One week's business is {c} inner tubes sold for ${d} apiece and {a} repairs charged at ${b} apiece. What are the takings for the week?",
     ['The repairs bring in [a*b=t1] dollars.', 'The tubes bring in [c*d=t2] dollars.', "The week's takings are [t1+t2=t3] dollars."]),
    (43, 1, dict(a=(6, 12), b=(4, 7), c=(3, 9), d=(12, 20)), [],
     '{p} makes {a} bowls a day for {b} days. In the kiln, {c} bowls crack. The others are sold at ${d} each. How much money do the bowls bring in?',
     'After {b} days of making {a} bowls a day, {p} loses {c} bowls that crack in the kiln. Each remaining bowl sells for ${d}. What is the income from the bowls?',
     ['{p} makes [a*b=t1] bowls.', 'The bowls that survive number [t1-c=t2].', 'They bring in [t2*d=t3] dollars.']),
    (44, 1, dict(a=(120, 360, 24), b=[4, 6], c=[10, 12]), [],
     '{p} has {a} holiday photos. An album page takes {b} photos, and an album has {c} pages. How many albums does {he} fill?',
     'Albums with {c} pages each are filled by {p} with holiday photos, {b} to a page. There are {a} photos. How many albums are filled?',
     ['The photos fill [a/b=t1] pages.', 'That makes [t1/c=t2] albums.']),
    (45, 1, dict(a=(6, 14), b=(3, 5), c=(4, 8), d=(30, 80, 10)), [],
     'On a busy evening the café run by {p} has {a} tables in use with {b} players at each. Every player pays a table fee of ${c}. In addition the café sells drinks for ${d} in total. What is the income for the evening?',
     '{p} runs a board game café. One evening drinks bring in ${d}. On top of that, each of the {b} players at each of the {a} busy tables pays a ${c} table fee. How much does the café take in that evening?',
     ['There are [a*b=t1] players.', 'The table fees come to [t1*c=t2] dollars.', 'With the drinks the income is [t2+d=t3] dollars.']),
    (46, 1, dict(a=[3, 4, 5, 6], b=(9, 14), c=(15, 40, 5)), [],
     '{p} goes to the cinema in a group of {a} people. Each ticket costs ${b}, and the group buys snacks for ${c} in total. All costs are shared equally. How much does each person pay?',
     'A group of {a} people, one of them {p}, visits the cinema. Snacks for the whole group cost ${c}, and tickets are ${b} per person. If everything is split evenly, what does one person pay?',
     ['The tickets cost [a*b=t1] dollars.', 'With the snacks the bill is [t1+c=t2] dollars.', 'Each person pays [t2/a=t3] dollars.']),
    (47, 1, dict(a=(4, 9), b=(3, 5), c=(2, 5), d=[10, 20]), [],
     '{p} plans a camping trip for {a} people lasting {c} days. Each person needs {b} litres of water a day, and the water is carried in containers of {d} litres. How many containers are needed?',
     'Water containers of {d} litres are packed for a camping trip planned by {p}. The trip lasts {c} days, and each of the {a} people needs {b} litres a day. How many containers must be packed?',
     ['Each day the group needs [a*b=t1] litres.', 'For the trip that is [t1*c=t2] litres.', 'The number of containers is [t2/d=t3].']),
    (48, 1, dict(a=(4, 8), b=(9, 16), c=(6, 20), d=(4, 12)), ['c != d'],
     '{p} looks after {a} tanks with {b} fish in each. This week {c} new fish arrive and {d} fish are moved to another shop. How many fish does {p} look after now?',
     'This week {d} fish were moved to another shop and {c} new fish arrived. Before that, {p} cared for {a} tanks of {b} fish each. How many fish are in {his} care now?',
     ['At the start there are [a*b=t1] fish.', 'With the new fish there are [t1+c=t2].', 'After the move there are [t2-d=t3] fish.']),
    (49, 1, dict(a=(4, 10), b=[50, 100, 150], c=(10, 30, 10), d=[1000, 2000, 3000]), [],
     '{p} fills {a} bird feeders. Each feeder uses {b} grams of seed a day. Seed comes in bags of {d} grams. How many bags does {he} use in {c} days?',
     'Seed for the {a} bird feeders of {p} comes in bags of {d} grams. A feeder goes through {b} grams a day. How many bags are used up over {c} days?',
     ['The feeders use [a*b=t1] grams a day.', 'Over the period that is [t1*c=t2] grams.', 'This equals [t2/d=t3] bags.']),
    (50, 1, dict(a=(5, 12), b=(18, 28, 2), c=(40, 100, 10), d=[8, 10]), [],
     "{p} milks {a} cows, and each cow gives {b} litres a day. Of one day's milk, {c} litres are sold fresh and the rest is made into cheese. It takes {d} litres of milk to make a kilogram of cheese. How many kilograms of cheese come from one day's milk?",
     "A kilogram of cheese takes {d} litres of milk. Each of the {a} cows that {p} milks gives {b} litres a day; from the whole day's milk, {c} litres are sold fresh, and cheese is made from what remains. How many kilograms of cheese does one day's milk yield?",
     ['The cows give [a*b=t1] litres a day.', 'The milk for cheese is [t1-c=t2] litres.', 'That makes [t2/d=t3] kilograms of cheese.']),
    (51, 1, dict(a=(10, 30), b=(4, 6), c=[2, 3]), [],
     '{p} shears {a} sheep and gets {b} kilograms of wool from each. A blanket takes {c} kilograms of wool. How many blankets can be woven?',
     'Weaving one blanket takes {c} kilograms of wool. {p} gets {b} kilograms from each of {a} sheep at shearing. How many blankets does the wool allow?',
     ['The wool weighs [a*b=t1] kilograms.', 'That is enough for [t1/c=t2] blankets.']),
    (52, 1, dict(a=(500, 900, 50), b=(8, 13), c=(14, 30)), [],
     '{p} starts the winter with {a} logs of firewood and burns {b} logs a day. How many logs are left after {c} days?',
     'Burning {b} logs a day, {p} draws on a woodpile of {a} logs. After {c} days, how many logs remain in the pile?',
     ['In that time {p} burns [b*c=t1] logs.', 'The logs left number [a-t1=t2].']),
    (53, 1, dict(a=(30, 60, 5), b=(8, 20), c=(1300, 1800, 100)), [],
     '{p} builds a garden wall with {b} rows of {a} bricks. {He} had {c} bricks delivered. How many bricks are left over?',
     'For a garden wall, {c} bricks are delivered to {p}. The wall has {b} rows, each of {a} bricks. How many bricks remain unused?',
     ['The wall takes [a*b=t1] bricks.', 'The bricks left over number [c-t1=t2].']),
    (54, 1, dict(a=(3, 8), b=(4, 7), c=(9, 12), d=(15, 30, 5)), ['a != b'],
     '{p} builds {a} shelf units. Each unit takes {b} boards at ${c} a board, and the screws for the whole job cost ${d}. How much do the materials cost?',
     'Materials for {a} shelf units are bought by {p}: screws for ${d} altogether, and {b} boards per unit at ${c} per board. What is the total cost of the materials?',
     ['The units need [a*b=t1] boards.', 'The boards cost [t1*c=t2] dollars.', 'With the screws the materials cost [t2+d=t3] dollars.']),
    (55, 1, dict(a=(16, 30), b=(6, 9), c=(10, 15)), [],
     '{p} fences a rectangular vegetable plot that is {a} metres long and {b} metres wide. The fence costs ${c} per metre. How much does the fence cost?',
     'A fence costing ${c} a metre goes around the rectangular vegetable plot of {p}. The plot measures {a} metres by {b} metres. What is the price of the fence?',
     ["The plot's perimeter is [2*(a+b)=t1] metres.", 'The fence costs [t1*c=t2] dollars.']),
    (56, 1, dict(a=(40, 90, 10), b=(15, 25, 5), c=(3, 8), d=(100, 300, 50)), [],
     'A tank on the farm of {p} contains {d} litres at the start. A pump adds {a} litres an hour while a leak loses {b} litres an hour. How many litres are in the tank after {c} hours?',
     '{p} runs a pump that adds {a} litres an hour to a farm tank, but a leak drains {b} litres an hour. The tank starts with {d} litres. How many litres does it contain after {c} hours?',
     ['Each hour the tank gains [a-b=t1] litres.', 'Over the hours it gains [t1*c=t2] litres.', 'The tank then holds [d+t2=t3] litres.']),
    (57, 1, dict(a=(3, 6), b=(150, 250, 50), c=(30, 60, 10), d=(4, 9)), [],
     '{p} has {a} full rain barrels of {b} litres each and uses {c} litres a day on the garden. How many litres are left after {d} days without rain?',
     'The garden of {p} takes {c} litres of water a day from {a} rain barrels, each holding {b} litres and full at the start. With no rain for {d} days, how many litres of water are left?',
     ['The barrels hold [a*b=t1] litres.', 'The garden uses [c*d=t2] litres.', 'The water left is [t1-t2=t3] litres.']),
    (58, 1, dict(a=(4, 9), b=(10, 14), c=(15, 30, 5), d=(2500, 4000, 500)), [],
     'A park committee chaired by {p} has a budget of ${d}. It installs {b} solar lamps along each of {a} paths, and a lamp costs ${c}. How much of the budget is left?',
     '{p} chairs a park committee that puts solar lamps along {a} paths, {b} lamps on each, at ${c} a lamp. The committee started with ${d}. How much money remains?',
     ['The park gets [a*b=t1] lamps.', 'They cost [t1*c=t2] dollars.', 'The budget left is [d-t2=t3] dollars.']),
    (59, 1, dict(a=(20, 45, 5), b=(2, 4), c=(5, 8)), [],
     '{p} packs {a} school kits for a charity. Each kit contains {b} notebooks and {c} pens. How many items does {he} pack in total?',
     'For a charity, {p} fills {a} kits with school supplies: {c} pens and {b} notebooks go into each kit. What is the total number of items packed?',
     ['One kit holds [b+c=t1] items.', 'All the kits hold [a*t1=t2] items.']),
    (60, 1, dict(a=[10, 12, 15, 20], b=(18, 30, 2), c=(4, 8), d=(25, 45, 5)), [],
     'A team of {a} players, captained by {p}, orders a jersey for every player at ${b} each and {c} balls at ${d} each. The players share the whole cost equally. How much does each player pay?',
     '{p} captains a team that buys {c} balls for ${d} apiece and one jersey per player for ${b} apiece. There are {a} players, and they split the bill evenly. What does one player pay?',
     ['The jerseys cost [a*b=t1] dollars.', 'The balls cost [c*d=t2] dollars.', 'The whole order costs [t1+t2=t3] dollars.', 'Each player pays [t3/a=t4] dollars.']),
    (61, 1, dict(a=(2, 5), b=(12, 19), c=(6, 8), d=(9, 11), e=(20, 45, 5)), [],
     '{p} buys museum tickets for a group of {a} adults and {c} children. An adult ticket costs ${b}, a child ticket costs ${d}, and a guide charges ${e} for the group. How much does the visit cost?',
     "A museum visit is arranged by {p} for {c} children and {a} adults. The guide's fee for the group is ${e}. Tickets are ${d} per child and ${b} per adult. What is the total cost of the visit?",
     ['The adult tickets cost [a*b=t1] dollars.', 'The child tickets cost [c*d=t2] dollars.', 'With the guide the visit costs [t1+t2+e=t3] dollars.']),
    (62, 1, dict(a=(4, 6), b=(2, 3), c=(7, 25)), [],
     'A taxi charges a base fare of ${a} plus ${b} for every kilometre. {p} rides {c} kilometres. How much is the fare?',
     '{p} takes a taxi for {c} kilometres. The meter starts at ${a} and adds ${b} per kilometre. What does the ride cost?',
     ['The distance charge is [b*c=t1] dollars.', 'The fare is [a+t1=t2] dollars.']),
    (63, 1, dict(a=(40, 70, 5), b=(20, 45, 5), c=[200, 250, 300, 400, 500]), ['a != b'],
     '{p} types {a} words a minute. A page of the report holds {c} words. How many pages does {he} type in {b} minutes?',
     'A report page holds {c} words. Typing at {a} words a minute for {b} minutes, how many pages does {p} produce?',
     ['{p} types [a*b=t1] words.', 'That fills [t1/c=t2] pages.']),
    (64, 1, dict(a=(20, 50, 10), b=(6, 18, 6)), [],
     '{p} practises the piano for {a} minutes every day. How many hours of practice is that over {b} days?',
     'Over {b} days, {p} sits at the piano {a} minutes each day. How many hours of practice does that add up to?',
     ['The practice time is [a*b=t1] minutes.', 'In hours that is [t1/60=t2].']),
    (65, 1, dict(a=(12, 40, 2), b=(3, 6)), [],
     '{p} runs a chess tournament with {a} players. In every round each player plays exactly one game. How many games are played in {b} rounds?',
     'In a chess tournament run by {p}, all {a} players are paired off in each round so that everyone plays one game. The tournament lasts {b} rounds. How many games take place?',
     ['One round has [a/2=t1] games.', 'The tournament has [t1*b=t2] games.']),
    (66, 1, dict(a=(40, 90, 5), b=(5, 7), c=(2, 4), d=(8, 12)), ['t2 % 100 == 0'],
     '{p} delivers a newspaper to {a} houses, {b} days a week. {He} is paid ${d} for every 100 papers delivered. How much does {he} earn in {c} weeks?',
     'For every 100 papers delivered, {p} earns ${d}. The round covers {a} houses and runs {b} days a week. What are the earnings after {c} weeks?',
     ['Each week {p} delivers [a*b=t1] papers.', 'Over the weeks that is [t1*c=t2] papers.', 'The earnings are [t2/100*d=t3] dollars.']),
    (67, 1, dict(a=(8, 20), b=(7, 12), c=(250, 400, 10)), ['a != b'],
     'The flower shop where {p} works starts the day with {c} roses. {p} ties {a} bouquets of {b} roses each. How many loose roses are left?',
     '{p} works in a flower shop and ties {a} bouquets, using {b} roses for each. The shop had {c} roses that morning. How many of the roses remain unused?',
     ['The bouquets use [a*b=t1] roses.', 'The roses left over number [c-t1=t2].']),
    (68, 1, dict(a=(40, 80, 5), b=(90, 150, 10), c=(3, 4)), [],
     '{p} sells {a} ice cream cones on each of the 5 weekdays and {b} cones on each of the 2 weekend days. A cone costs ${c}. How much money does {he} take in over the week?',
     'At ${c} a cone, {p} sells ice cream all week: {b} cones on each of the 2 weekend days and {a} cones on each of the 5 weekdays. What are the takings for the week?',
     ['On the weekdays {p} sells [a*5=t1] cones.', 'On the weekend {he} sells [b*2=t2] cones.', "The week's total is [t1+t2=t3] cones.", 'The takings are [t3*c=t4] dollars.']),
    (69, 1, dict(a=(4, 8), b=(2, 3), c=(3, 9)), [],
     'A car park charges ${a} for the first hour and ${b} for each further hour. {p} parks for {c} hours. How much does {he} pay?',
     '{p} leaves the car in a car park for {c} hours. The first hour costs ${a}; every hour after that costs ${b}. What is the parking fee?',
     ['After the first hour there are [c-1=t1] further hours.', 'They cost [t1*b=t2] dollars.', 'The fee is [a+t2=t3] dollars.']),
    (70, 1, dict(a=(600, 1000, 50), b=(30, 50, 10), c=(8, 14)), [],
     'A goods lift can carry {a} kilograms. {p} has loaded {c} boxes that weigh {b} kilograms each. How many more boxes of the same weight can the lift take?',
     '{p} loads boxes of {b} kilograms each into a goods lift with a limit of {a} kilograms. So far {c} boxes are inside. How many additional boxes fit without going over the limit?',
     ['The loaded boxes weigh [b*c=t1] kilograms.', 'The lift can take [a-t1=t2] more kilograms.', 'That is [t2/b=t3] more boxes.']),
    (71, 1, dict(a=(8, 15), b=(16, 25), c=(380, 500, 20)), [],
     'A scout troop led by {p} wants to sell {c} raffle tickets. Up to now each of the {a} scouts has sold {b} tickets. How many tickets does the troop still have to sell?',
     "{p} leads a troop of {a} scouts, each of whom has sold {b} raffle tickets up to now. The troop's goal is {c} tickets. How many tickets short of the goal is the troop?",
     ['The scouts have sold [a*b=t1] tickets.', 'The tickets still to sell number [c-t1=t2].']),
    (72, 1, dict(a=(5, 9), b=(16, 24), c=(2, 4), d=(10, 15, 5)), [],
     '{p} directs a rehearsal of {a} scenes, and each scene takes {b} minutes. There are {c} breaks of {d} minutes each. How many minutes does the rehearsal last?',
     'A rehearsal directed by {p} includes {c} breaks lasting {d} minutes each. The cast works through {a} scenes at {b} minutes per scene. What is the total length of the rehearsal in minutes?',
     ['The scenes take [a*b=t1] minutes.', 'The breaks take [c*d=t2] minutes.', 'The rehearsal lasts [t1+t2=t3] minutes.']),
    (73, 1, dict(a=(5, 20, 5), b=[200, 400], c=(2, 4)), [],
     '{p} jogs {a} laps of a {b}-metre track on each of {c} days. How many kilometres does {he} jog altogether?',
     'On each of {c} days, {p} runs {a} laps around a track that is {b} metres long. What is the total distance in kilometres?',
     ['Each day {p} jogs [a*b=t1] metres.', 'Over the days that is [t1*c=t2] metres.', 'In kilometres this is [t2/1000=t3].']),
    (74, 1, dict(a=(2, 5), b=(70, 120, 10), c=(2, 4), d=(8, 12)), [],
     '{p} books a room for {c} people for {a} nights at ${b} a night. Breakfast costs ${d} per person per night, and all of them take it every night. What is the total bill?',
     'A hotel room costs ${b} a night, and breakfast is ${d} per person for each night. {p} books one room for {a} nights for {c} people, all of whom have breakfast every morning. How much is the bill in total?',
     ['The room costs [a*b=t1] dollars.', 'Breakfast costs [c*d*a=t2] dollars.', 'The bill is [t1+t2=t3] dollars.']),
    (75, 1, dict(a=(90, 150, 5), b=(8, 14), c=(3, 6)), [],
     '{p} has {a} boxes to move to a new flat. The van takes {b} boxes per trip. How many boxes are still at the old flat after {c} trips?',
     'A van carrying {b} boxes on every trip is used by {p} to move {a} boxes. After {c} trips, how many boxes have not yet been moved?',
     ['The trips move [b*c=t1] boxes.', 'The boxes still to move number [a-t1=t2].']),
    (76, 1, dict(a=(2, 5), b=(2, 3), c=(2, 4), d=(3, 5), e=[20, 50]), ['b != d'],
     'At a market stall {p} buys {a} kilograms of potatoes at ${b} a kilogram and {c} kilograms of carrots at ${d} a kilogram. {He} pays with a ${e} note. How much change does {he} receive?',
     '{p} pays a market trader with a ${e} note. The purchase is {c} kilograms of carrots, priced at ${d} per kilogram, and {a} kilograms of potatoes, priced at ${b} per kilogram. What change is due?',
     ['The potatoes cost [a*b=t1] dollars.', 'The carrots cost [c*d=t2] dollars.', 'The change is [e-t1-t2=t3] dollars.']),
    (77, 1, dict(a=(4, 9), b=[6, 8, 12], c=[16, 18, 24]), [],
     '{p} orders {a} pizzas for a class party. Each pizza is cut into {b} slices, and the slices are shared equally among {c} students. How many slices does each student get?',
     'For a class party with {c} students, {p} orders pizza. There are {a} pizzas of {b} slices each, shared out equally. How many slices are there per student?',
     ['The pizzas have [a*b=t1] slices.', 'Each student gets [t1/c=t2] slices.']),
    (78, 1, dict(a=(12, 30), b=(3, 5), c=[6, 10]), [],
     '{p} prepares {a} posters for a science fair. Each poster needs {b} fresh markers, and markers are sold in packs of {c}. How many packs does {he} need?',
     'Markers come in packs of {c}. For a science fair, {p} makes {a} posters and uses {b} fresh markers on each one. How many packs are required?',
     ['The posters need [a*b=t1] markers.', 'That is [t1/c=t2] packs.']),
    (79, 1, dict(a=(3, 7), b=(100, 150, 10), c=(8, 12), d=(13, 16)), [],
     '{p} feeds {a} elephants and {c} zebras at a wildlife park. An elephant eats {b} kilograms of fodder a day and a zebra eats {d} kilograms. How many kilograms of fodder are needed each day?',
     'At a wildlife park, each zebra gets {d} kilograms of fodder a day and each elephant gets {b} kilograms. {p} feeds {c} zebras and {a} elephants. What is the daily amount of fodder in kilograms?',
     ['The elephants eat [a*b=t1] kilograms a day.', 'The zebras eat [c*d=t2] kilograms a day.', 'Together they need [t1+t2=t3] kilograms a day.']),
    (80, 1, dict(a=(21, 45), b=(12, 20), c=(60, 150, 10), d=(3, 6)), [],
     'On one crossing, the ferry that {p} captains carries {a} cars and {c} foot passengers. A car pays ${b} and a foot passenger pays ${d}. How much money does the crossing bring in?',
     '{p} captains a ferry. A foot passenger pays ${d} and a car pays ${b}. One crossing carries {c} foot passengers and {a} cars. What is the income from that crossing?',
     ['The cars pay [a*b=t1] dollars.', 'The foot passengers pay [c*d=t2] dollars.', 'The crossing brings in [t1+t2=t3] dollars.']),
    (81, 1, dict(a=(6, 11), b=(45, 110, 5)), [],
     'A magazine costs ${a} a month, or ${b} for a full year paid at once. How much does {p} save in a year by paying for the full year?',
     '{p} can pay ${b} at once for a year of a magazine instead of ${a} every month. What is the saving over one year?',
     ['Paying monthly costs [12*a=t1] dollars a year.', 'The saving is [t1-b=t2] dollars.']),
    (82, 1, dict(a=(18, 40), b=(6, 9), c=(3, 5), d=(100, 250, 10)), [],
     "The coffee cart of {p} sells {a} cups an hour for {b} hours. A cup costs ${c}, and the day's costs are ${d}. What is the day's profit?",
     '{p} runs a coffee cart with daily costs of ${d}. Cups sell at ${c} each, and for {b} hours the cart sells {a} cups an hour. How much profit does the day bring?',
     ['The cart sells [a*b=t1] cups.', 'The sales are [t1*c=t2] dollars.', 'The profit is [t2-d=t3] dollars.']),
    (83, 1, dict(a=(5, 9), b=(2, 4), c=(40, 60, 5)), [],
     '{p} sews {a} dresses, and each dress takes {b} metres of fabric cut from a bolt of {c} metres. How many metres of fabric are left on the bolt?',
     'A bolt holds {c} metres of fabric. {p} cuts {b} metres from it for each of {a} dresses. What length of fabric, in metres, remains on the bolt?',
     ['The dresses take [a*b=t1] metres.', 'The fabric left is [c-t1=t2] metres.']),
    (84, 1, dict(a=(6, 14), b=(20, 40, 4), c=(6, 12), d=(100, 400, 50)), [],
     'The warehouse that {p} manages receives {a} pallets. Each pallet carries {b} boxes with {c} items in every box. After {d} items are shipped out, how many of these items remain in stock?',
     '{p} manages a warehouse. A delivery brings {a} pallets of {b} boxes each, and every box contains {c} items. Later {d} of the items are shipped out. How many remain?',
     ['The pallets carry [a*b=t1] boxes.', 'The boxes contain [t1*c=t2] items.', 'After shipping there are [t2-d=t3] items.']),
    (85, 1, dict(a=(12, 30), b=(15, 24), c=(20, 80), d=(30, 90)), ['c != d'],
     'The stamp album of {p} has {a} full pages with {b} stamps on each, and {c} loose stamps lie in an envelope. {He} sells {d} stamps to another collector. How many stamps does {he} have left?',
     '{p} sells {d} stamps to another collector. Before the sale {he} had {c} loose stamps in an envelope and an album of {a} full pages, {b} stamps to a page. How many stamps remain?',
     ['The album holds [a*b=t1] stamps.', 'With the loose ones {p} had [t1+c=t2] stamps.', 'After the sale [t2-d=t3] stamps are left.']),
    (86, 1, dict(a=(240, 720, 20), b=(8, 14, 2), c=(15, 25, 5)), [],
     '{p} must work through {a} practice questions. {He} does {b} questions on each of the 5 weekdays and {c} questions on each of the 2 weekend days. How many weeks does it take?',
     'Practice questions are done by {p} at a rate of {c} on each of the 2 weekend days and {b} on each of the 5 weekdays. There are {a} questions in all. After how many weeks are they finished?',
     ['On the weekdays {p} does [5*b=t1] questions.', 'On the weekend {he} does [2*c=t2] questions.', 'Each week that is [t1+t2=t3] questions.', 'The questions take [a/t3=t4] weeks.']),
    (87, 1, dict(a=(6, 15), b=(3, 6), c=(4, 10), d=(950, 1200, 50)), [],
     'A food bank coordinated by {p} needs {d} volunteer hours this season. So far {a} volunteers have each worked {b} hours a week for {c} weeks. How many hours are still needed?',
     "{p} coordinates a food bank. For {c} weeks, {a} volunteers have put in {b} hours a week each. The season's target is {d} volunteer hours. How many more hours are required?",
     ['Each week the volunteers work [a*b=t1] hours.', 'So far that is [t1*c=t2] hours.', 'The hours still needed are [d-t2=t3].']),
    (88, 1, dict(a=(12, 30), b=(6, 10), c=(2, 5)), [],
     'In a charity run organised by {p}, {a} runners each cover {b} kilometres. A sponsor gives ${c} for every kilometre run. How much does the sponsor give?',
     "{p} organises a charity run with a sponsor who pays ${c} per kilometre. There are {a} runners, and each of them runs {b} kilometres. What is the sponsor's total contribution?",
     ['The runners cover [a*b=t1] kilometres.', 'The sponsor gives [t1*c=t2] dollars.']),
    (89, 1, dict(a=(900, 1800, 60), b=(120, 300, 60), c=[3, 4, 5]), [],
     '{p} shares a flat with others, {c} people in all. The monthly rent is ${a} and the utilities are ${b}. They split everything equally. How much does each person pay a month?',
     "A flat is shared by {c} people, including {p}. Utilities come to ${b} a month and the rent to ${a}. With all costs divided equally, what is one person's monthly share?",
     ['The monthly costs are [a+b=t1] dollars.', 'Each person pays [t1/c=t2] dollars.']),
    (90, 1, dict(a=(12, 20), b=(10, 30, 5), c=[10, 12, 15]), [],
     'A hose delivers {a} litres of water a minute, and {p} waters the lawn for {b} minutes. How many watering cans of {c} litres would hold the same amount of water?',
     '{p} waters the lawn for {b} minutes with a hose that gives {a} litres a minute. How many {c}-litre watering cans would that amount of water fill?',
     ['The hose delivers [a*b=t1] litres.', 'That equals [t1/c=t2] watering cans.']),
    (91, 2, dict(a=(1200, 3000, 100), b=(80, 100, 10), c=(40, 70, 10)), [],
     '{p} and {q} work on a jigsaw puzzle of {a} pieces. Every evening {p} places {b} pieces and {q} places {c} pieces. How many evenings do they need to finish the puzzle?',
     'A jigsaw puzzle has {a} pieces. Working together each evening, {q} fits {c} pieces while {p} fits {b}. After how many evenings is the puzzle complete?',
     ['Together they place [b+c=t1] pieces an evening.', 'The puzzle takes [a/t1=t2] evenings.']),
    (92, 1, dict(a=(40, 90, 10), b=(6, 8), c=(2, 3), d=(15, 35, 5)), [],
     "A workshop supervised by {p} makes {a} wooden toy cars an hour. It runs {c} shifts of {b} hours a day, and {d} of the day's cars fail inspection. How many good cars are made in a day?",
     '{p} supervises a workshop that runs {c} shifts a day, each {b} hours long, and turns out {a} wooden toy cars an hour. Inspection rejects {d} cars a day. What is the daily number of good cars?',
     ['The workshop runs [b*c=t1] hours a day.', 'It makes [a*t1=t2] cars a day.', 'The good cars number [t2-d=t3].']),
    (93, 1, dict(a=(64, 160, 8), b=[6, 8, 10], c=(20, 40, 5)), [],
     '{p} plans a wedding dinner for {a} guests at tables that seat {b}, with every seat taken. Every table gets a flower centrepiece costing ${c}. How much do the centrepieces cost?',
     'Flower centrepieces at ${c} each go on every table at a wedding dinner planned by {p}. The {a} guests sit at tables of {b}. What is the total cost of the centrepieces?',
     ['The dinner needs [a/b=t1] tables.', 'The centrepieces cost [t1*c=t2] dollars.']),
    (94, 1, dict(a=(3, 7), b=(4, 9), c=(30, 60, 5), d=(2, 3)), [],
     'On a road trip {p} passes {a} toll gates that charge ${b} each and uses {c} litres of fuel at ${d} a litre. How much does the trip cost in tolls and fuel?',
     '{p} takes a road trip that burns {c} litres of fuel, bought at ${d} per litre, and goes through {a} toll gates at ${b} per gate. What do fuel and tolls cost together?',
     ['The tolls cost [a*b=t1] dollars.', 'The fuel costs [c*d=t2] dollars.', 'Together they cost [t1+t2=t3] dollars.']),
    (95, 1, dict(a=(8, 20), b=(25, 45, 5), c=[50, 100]), [],
     '{p} makes {a} bracelets for a craft fair, with {b} beads on each. Beads are sold in packs of {c}. How many packs does {he} use?',
     'Packs of {c} beads supply {p}, who strings {b} beads onto each of {a} bracelets for a craft fair. How many packs are used up?',
     ['The bracelets need [a*b=t1] beads.', 'That is [t1/c=t2] packs.']),
    (96, 1, dict(a=(8, 15), b=(4, 8), c=(16, 30)), [],
     '{p} learns {a} new words on each of the 7 days of a week but forgets {c} of them by the end of each week. How many of the new words does {he} still know after {b} weeks?',
     'By the end of each week {p} has forgotten {c} of the words learned in it, although {he} studies {a} new words on every one of its 7 days. How many newly learned words are still remembered after {b} weeks?',
     ['Each week {p} learns [7*a=t1] words.', 'After forgetting some, [t1-c=t2] words stay each week.', 'After the weeks {he} still knows [t2*b=t3] of the new words.']),
    (97, 1, dict(a=(18, 40), b=(3, 4), c=(6, 10), d=(60, 200, 20)), [],
     'A choir directed by {p} has {a} members, and each needs a robe made from {b} metres of cloth. The cloth costs ${c} a metre, and sewing all the robes costs ${d}. How much does the choir pay for the robes in all?',
     '{p} directs a choir that orders robes for its {a} members. Sewing them all costs ${d}; each robe takes {b} metres of cloth at ${c} per metre. How much do the robes cost in total?',
     ['The robes need [a*b=t1] metres of cloth.', 'The cloth costs [t1*c=t2] dollars.', 'With the sewing the robes cost [t2+d=t3] dollars.']),
    (98, 1, dict(a=(9, 20), b=(6, 8), c=(4, 5), d=(2, 3)), [],
     'A cable car operated by {p} has {a} cabins, and each cabin carries {b} people. Every cabin makes {c} trips up the mountain an hour. How many people can go up in {d} hours?',
     '{p} operates a cable car on which each of the {a} cabins makes {c} trips up the mountain per hour, carrying {b} people a trip. What is the number of people that can be taken up in {d} hours?',
     ['One round of all cabins carries [a*b=t1] people.', 'In an hour that is [t1*c=t2] people.', 'In the given time it is [t2*d=t3] people.']),
    (99, 1, dict(a=(4, 9), b=(10, 18), c=(5, 12), d=(3, 8)), [],
     'Each week of winter {p} shovels {a} driveways for ${b} each and spends ${c} on road salt. How much money does {he} have from this work after {d} weeks?',
     '{p} earns ${b} per driveway shovelling snow and clears {a} driveways a week. Road salt costs {him} ${c} a week. After {d} weeks, how much is left from the earnings?',
     ['Each week {p} earns [a*b=t1] dollars.', 'After the salt {he} keeps [t1-c=t2] dollars a week.', 'After the weeks {he} has [t2*d=t3] dollars.']),
    (100, 1, dict(a=(1200, 3600, 300), b=[300, 400, 600], c=(18, 30, 2)), [],
     'The office that {p} manages has to print {a} pages. One ink cartridge lasts for {b} pages and costs ${c}. How much does the ink for the job cost?',
     'An ink cartridge costing ${c} prints {b} pages. {p} manages an office with a print job of {a} pages. What is the cost of the ink needed?',
     ['The job needs [a/b=t1] cartridges.', 'The ink costs [t1*c=t2] dollars.']),
]

FIELDS = ('number', 'persons', 'integers', 'ok', 'q1', 'q2', 'solution')
BY_NUMBER = {t[0]: dict(zip(FIELDS, t)) for t in TEMPLATES}
STEP = re.compile(r'\[([^\[\]=]+)=([a-z]\w*)\]')
WORD = re.compile(r'[A-Za-z_]\w*')
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod}
_CMP = {ast.Lt: operator.lt, ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}


def evaluate(expression, env=None):
    """Value of an arithmetic expression (+ - * / %, parentheses, integers, names of env) as a Fraction, or of one comparison
    of two such expressions as a bool. Nothing else is accepted."""
    def ev(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.Name) and env is not None and node.id in env:
            return Fraction(env[node.id])
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
            return _CMP[type(node.ops[0])](ev(node.left), ev(node.comparators[0]))
        raise ValueError('Expression not accepted: ' + expression)
    return ev(ast.parse(expression, mode='eval').body)


def draw_integer(rng, spec):
    if isinstance(spec, list):
        return int(spec[int(rng.integers(0, len(spec)))])
    low, high, step = (tuple(spec) + (1,))[:3]
    return int(low + step * int(rng.integers(0, (high - low) // step + 1)))


def draw(template, rng):
    """Persons [(name, gender)] and integers of one draw, in the fixed order of the template."""
    persons = []
    for _ in range(template['persons']):
        while True:
            gender = 'fm'[int(rng.integers(0, 2))]
            pool = FEMALE if gender == 'f' else MALE
            name = pool[int(rng.integers(0, len(pool)))]
            if all(name != other for other, _ in persons):
                break
        persons.append((name, gender))
    return persons, {k: draw_integer(rng, spec) for k, spec in template['integers'].items()}


def words_of(persons):
    out = {}
    for i, (name, gender) in enumerate(persons):
        out[PERSONS[i]] = name
        for key, word in PRONOUNS[gender].items():
            out[key if i == 0 else key + '2'] = word
    return out


def render(template, persons, integers):
    """(question in wording 1, question in wording 2, solution, answer), or None when a computed value is not a positive
    integer or a condition fails."""
    env, words, lines = dict(integers), words_of(persons), []
    for step in template['solution']:
        parts, pos = [], 0
        for m in STEP.finditer(step):
            value = evaluate(m.group(1), env)
            if value.denominator != 1 or value <= 0 or m.group(2) in env:
                return None
            env[m.group(2)] = int(value)
            shown = WORD.sub(lambda w: str(env[w.group(0)]), m.group(1))
            parts += [step[pos:m.start()], f'{shown} = <<{shown}={int(value)}>>{int(value)}']
            pos = m.end()
        lines.append(''.join(parts + [step[pos:]]).format(**words))
    if not all(evaluate(c, env) is True for c in template['ok']):
        return None
    answer = env[STEP.findall(template['solution'][-1])[-1][1]]
    fill = dict(words, **{k: str(v) for k, v in integers.items()})
    return template['q1'].format(**fill), template['q2'].format(**fill), '\n'.join(lines + [f'#### {answer}']), answer


def instances(number, n):
    """The first n instances of a template (see the module text)."""
    template, out = BY_NUMBER[number], []
    for k in range(n):
        for attempt in range(MAX_ATTEMPTS):
            rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, number, k, attempt]))
            persons, integers = draw(template, rng)
            done = render(template, persons, integers)
            if done is None:
                continue
            names = [name for name, _ in persons]
            if out and (set(names) & set(out[-1]['names']) or done[3] == out[-1]['answer']
                        or any(integers[s] == out[-1]['integers'][s] for s in integers) or any(integers == o['integers'] for o in out)):
                continue
            out.append(dict(template=number, instance=k, attempt=attempt, names=names, genders=[g for _, g in persons],
                            integers=integers, q1=done[0], q2=done[1], solution=done[2], answer=done[3]))
            break
        else:
            raise RuntimeError(f'No valid draw for template {number}, instance {k}')
    return out


def instance(number, k):
    return instances(number, k + 1)[k]


def source_sha256():
    with open(__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
