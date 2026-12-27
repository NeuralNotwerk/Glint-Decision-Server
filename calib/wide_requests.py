"""wide_requests.py OUT: 30 invented choice requests with 11 to 40 options (real traffic has none over 10): routing, language, topic and
code look-ups, two questions each. Deterministic; nothing from real traffic."""
import json,sys,random
rng=random.Random(7); R=[]
T={"department":("Which team should handle this message?",{"billing":"invoices, refunds, double charges","shipping":"parcels, delivery dates, lost packages","accounts":"sign-in, passwords, profile data","hardware":"broken or overheating devices","network":"connection drops, slow downloads","security":"phishing, stolen credentials","legal":"contracts, terms, data requests","sales":"quotes, new orders, volume discounts","hiring":"applications and interviews","press":"journalists and interviews","facilities":"doors, heating, office space","training":"courses and certificates","translation":"text in the wrong language","mobile":"the phone app","api":"developer keys, webhooks, rate limits","accessibility":"screen readers, captions, contrast","procurement":"suppliers and purchase orders","events":"conferences and webinars","feedback":"praise or a suggestion with nothing to do","other":None}),
"topic":("What is the text mainly about?",["astronomy","botany","chemistry","economics","football","geology","history","jazz","law","medicine","oceans","painting","railways","robotics","sailing","textiles","volcanoes","weather","wine","zoology","chess","architecture","bread baking","bicycles"]),
"month":("Which month does the text point to?",["January","February","March","April","May","June","July","August","September","October","November","December","no month is given"])}
S=[("I was charged twice for order 1182 on 3 March and would like one payment back.",),("The parcel says delivered but nobody here has seen it. It was due in the second week of July.",),("My screen reader skips the whole checkout form since the update.",),("Our webhook gets a 429 after about forty calls a minute. Can the limit be raised?",),
("The basalt columns formed as thick lava cooled slowly from both sides, cracking into hexagons.",),("She castled late, gave up the exchange and won the endgame with two connected pawns.",),("The dough rests overnight in the cold; bake it on a very hot stone with steam for the first ten minutes.",),
("The narrow-gauge line climbs 900 metres in eleven kilometres and closes when the October snow arrives.",),("An email that looks like it comes from our bank asks staff to confirm their passwords on a strange address.",),("Could you quote us for four hundred seats, paid yearly, starting in January?",),
("The laptop gets too hot to touch and switches itself off after ten minutes of video.",),("Thank you, the new dashboard is lovely. Nothing to do here.",),("A reporter from the evening paper wants to talk to somebody about the outage.",),("The door on the third floor does not lock and the heating is stuck at 26 degrees.",),("Bitte schicken Sie mir die Rechnung vom Dezember noch einmal auf Deutsch.",)]
for i,(s,) in enumerate(S):
    for v in (0,1):
        q={}
        for k in ("department","topic","month")[v:v+2] if i%2 else ("month","department","topic")[v:v+2]:
            ins,c=T[k]; keys=list(c); n=max(11,rng.randint(11,len(keys))) if len(keys)>13 else len(keys); pick=sorted(rng.sample(keys,n),key=keys.index)
            q[k]={"type":"choice","instructions":ins,"criteria":{x:c[x] for x in pick} if isinstance(c,dict) else {x:None for x in pick}}
        R.append({"id":f"wide-{i}-{v}","purpose":"wide","request":{"state":s if v else {"channel":"mail","text":s},"questions":q}})
open(sys.argv[1],"w").writelines(json.dumps(r,ensure_ascii=False)+"\n" for r in R)
print(len(R),"requests",sum(len(r["request"]["questions"]) for r in R),"questions, options",sorted({len(q["criteria"]) for r in R for q in r["request"]["questions"].values()}))
