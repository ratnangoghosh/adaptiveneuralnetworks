"""
============================================================
 Adaptive NLP — LARGE-SCALE Dataset Builder
 Target: ~15,000–25,000 labeled training records
============================================================
Outputs:
  slang_lexicon_full.csv          (300+ slang terms)
  bio_tagged_sentences_full.csv   (all BIO-tagged tokens)
  normalization_pairs_full.csv    (slang ↔ standard English)
  continual_stream_full.jsonl     (temporal batches by era)
  augmented_sentences.csv         (template-generated extras)
  negative_examples.csv           (non-slang sentences)
  multi_slang_sentences.csv       (sentences with 2+ slang)
  dataset_splits/
      train_full.json
      val_full.json
      test_full.json
  dataset_stats.txt
"""

import json, csv, random, os, re, itertools
from collections import defaultdict

random.seed(42)
os.makedirs("dataset_splits", exist_ok=True)

# ══════════════════════════════════════════════════════════
#  MASTER SLANG LEXICON  (300+ entries)
# ══════════════════════════════════════════════════════════
SLANG = [
    # ── 2010 – 2012 ──────────────────────────────────────
    {"term":"swag",        "normalized":"style/confidence","category":"fashion",        "era":"2010",
     "definition":"having cool style or confidence",
     "examples":["He's got so much swag.","That outfit is full of swag.","She walked in with pure swag.",
                 "His swag is unmatched.","Swag on a hundred today.","Living life with swag.",
                 "That move had swag written all over it.","Pure swag from start to finish."]},
    {"term":"YOLO",        "normalized":"you only live once","category":"attitude",     "era":"2011",
     "definition":"you only live once; used to justify risky behavior",
     "examples":["YOLO, let's jump off the cliff!","I quit my job — YOLO.","Ate the whole pizza because YOLO.",
                 "YOLO is a valid life philosophy.","She moved abroad, said YOLO.","YOLO mentality got him far.",
                 "Bought the shoes because YOLO.","YOLO and no regrets."]},
    {"term":"bae",         "normalized":"significant other/darling","category":"relationship","era":"2012",
     "definition":"a term of endearment for a romantic partner",
     "examples":["She's my bae forever.","Missing my bae today.","Bae surprised me with flowers.",
                 "Bae understood exactly what I needed.","Date night with bae tonight.",
                 "My bae is the best cook.","Bae texted me good morning.","Nothing beats cuddles with bae."]},
    {"term":"feels",       "normalized":"emotions","category":"emotion",                "era":"2012",
     "definition":"strong emotions; an emotional reaction",
     "examples":["That movie gave me all the feels.","So many feels right now.",
                 "The feels hit hard after that song.","I can't handle these feels.",
                 "Right in the feels.","Unexpected feels from a dog video.",
                 "That ending gave me major feels.","She gave me feels I didn't expect."]},
    {"term":"on fleek",    "normalized":"perfectly done","category":"praise",           "era":"2014",
     "definition":"perfectly executed or styled",
     "examples":["Her eyebrows are on fleek.","That presentation was on fleek.",
                 "Outfit on fleek today.","His speech was on fleek.",
                 "Everything she does is on fleek.","On fleek from head to toe.",
                 "That design is totally on fleek.","Her makeup was on fleek."]},
    {"term":"squad",       "normalized":"friend group","category":"social_group",       "era":"2014",
     "definition":"a close group of friends",
     "examples":["Hanging out with the squad tonight.","Squad goals right here.",
                 "My squad always has my back.","The whole squad showed up.",
                 "Can't wait to see the squad.","Squad trip this weekend.",
                 "Squad goals achieved.","She rolled in with the whole squad."]},
    {"term":"squad goals",  "normalized":"ideal friendship group","category":"aspiration","era":"2014",
     "definition":"a group of friends one aspires to be like",
     "examples":["That friend group is squad goals.","Absolutely squad goals energy.",
                 "Their road trip is squad goals.","Squad goals if I've ever seen it.",
                 "This group is squad goals personified.","That photo screams squad goals.",
                 "Total squad goals vibes.","Squad goals with those matching fits."]},
    {"term":"basic",       "normalized":"mainstream/unoriginal","category":"insult",    "era":"2012",
     "definition":"unoriginal, following mainstream trends without individual style",
     "examples":["She's so basic with her pumpkin spice latte.","That opinion is pretty basic.",
                 "Nothing wrong with being a little basic.","He's basic but loveable.",
                 "The most basic Halloween costume.","Basic taste in music.",
                 "Don't be so basic.","That playlist is painfully basic."]},
    {"term":"thirsty",     "normalized":"desperate for attention","category":"behavior_descriptor","era":"2012",
     "definition":"desperately seeking attention or validation",
     "examples":["He's so thirsty for likes.","That comment was thirsty.",
                 "Don't be thirsty on social media.","She's thirsty for clout.",
                 "Thirsty for validation constantly.","That post was so thirsty.",
                 "Being thirsty online never works.","He came across as thirsty."]},
    {"term":"fomo",        "normalized":"fear of missing out","category":"emotion",     "era":"2013",
     "definition":"anxiety from fear of missing out on events",
     "examples":["Major FOMO seeing their vacation pics.","FOMO hit hard when I saw the party.",
                 "She skipped it and got FOMO later.","Social media FOMO is real.",
                 "No FOMO if you just go.","FOMO made me buy a ticket last minute.",
                 "The FOMO was unbearable.","He suffered serious FOMO."]},
    {"term":"shade",       "normalized":"subtle insult","category":"social_act",        "era":"2013",
     "definition":"subtle or indirect insult or disrespect",
     "examples":["She threw shade without blinking.","That comment was pure shade.",
                 "Throwing shade at the competition.","Read the shade in that smile.",
                 "He threw serious shade in that interview.","Subtle shade is the best shade.",
                 "She's a master at throwing shade.","That tweet was full of shade."]},
    {"term":"throw shade",  "normalized":"subtly insult","category":"social_act",       "era":"2013",
     "definition":"to subtly insult or disrespect someone",
     "examples":["She loves to throw shade.","He threw shade at his ex.",
                 "Stop throwing shade and say it directly.","They throw shade on every post.",
                 "Throwing shade professionally.","She threw shade with just her eyes.",
                 "Don't throw shade if you can't take it.","Always throwing shade in interviews."]},
    {"term":"extra",       "normalized":"exaggerated/over-the-top","category":"behavior_descriptor","era":"2013",
     "definition":"being overly dramatic or exaggerated",
     "examples":["She is so extra sometimes.","That reaction was completely extra.",
                 "He's extra but I love him.","Extra for no reason.",
                 "The most extra person in the room.","Being extra is kind of her brand.",
                 "Way too extra for a Tuesday.","Extra behavior at a normal dinner."]},
    {"term":"dead",        "normalized":"extremely amused/shocked","category":"exclamation","era":"2014",
     "definition":"an expression of dying of laughter or shock",
     "examples":["I'm dead, that was hilarious.","She said that and I was dead.",
                 "Completely dead after that video.","I'm literally dead right now.",
                 "Dead from laughing too hard.","That joke had me dead.",
                 "I'm dead, he actually did it.","Bro I'm dead at that reaction."]},
    {"term":"goals",       "normalized":"aspirational","category":"aspiration",         "era":"2014",
     "definition":"something or someone one aspires to be like",
     "examples":["Their relationship is goals.","That house is literally goals.",
                 "Her career is goals.","Absolute life goals.","That body is goals honestly.",
                 "Friendship goals right there.","Their lifestyle is goals.",
                 "His dedication is goals."]},
    {"term":"lit",         "normalized":"exciting/excellent","category":"positive_sentiment","era":"2015",
     "definition":"something extremely fun, exciting, or of high quality",
     "examples":["That party was so lit.","This song is absolutely lit.",
                 "The event was lit from start to finish.","City is lit tonight.",
                 "Weekend was lit fr.","Lit atmosphere at that concert.",
                 "Everything about it was lit.","That game was straight lit."]},
    {"term":"fire",        "normalized":"excellent","category":"positive_sentiment",    "era":"2014",
     "definition":"something of very high quality",
     "examples":["His new album is straight fire.","That fit is fire.",
                 "Her performance was fire.","This food is fire no cap.",
                 "The beat is straight fire.","Everything she does is fire.",
                 "That design? Fire.","Her speech was fire from the first word."]},
    {"term":"salty",       "normalized":"bitter/upset","category":"negative_sentiment", "era":"2013",
     "definition":"feeling bitter or upset",
     "examples":["He's been salty since he lost.","Don't be salty about it.",
                 "She's salty she didn't get picked.","So salty for no reason.",
                 "Why are you salty?","Still salty about that game.",
                 "Getting salty over nothing.","She was noticeably salty all day."]},
    {"term":"pressed",     "normalized":"stressed/upset","category":"negative_sentiment","era":"2015",
     "definition":"to be stressed or angry",
     "examples":["Why are you so pressed?","She's pressed over nothing.",
                 "Don't get pressed about it.","He was pressed after the loss.",
                 "Stop being so pressed.","Pressed for absolutely no reason.",
                 "She gets pressed easily.","Why is everyone pressed today?"]},
    {"term":"cap",         "normalized":"lie","category":"truth_assertion",             "era":"2017",
     "definition":"a lie or falsehood",
     "examples":["Stop capping bro.","That story is cap.","He's all cap.",
                 "This is pure cap.","Cap alert.","Everything she said was cap.",
                 "You're capping and we all know it.","Major cap energy from him."]},
    {"term":"no cap",      "normalized":"honestly/for real","category":"truth_assertion","era":"2017",
     "definition":"no lie; being completely honest",
     "examples":["No cap this is the best food I've had.","No cap she looked amazing.",
                 "No cap that was scary.","No cap I'm impressed.",
                 "No cap this is the hardest I've worked.","No cap he's the best.",
                 "I loved every second no cap.","No cap she carried the whole team."]},
    {"term":"bet",         "normalized":"okay/agreed","category":"agreement",           "era":"2016",
     "definition":"agreement or acknowledgment",
     "examples":["Bet, I'll be there at 8.","You got the tickets? Bet.",
                 "Bet, sounds good to me.","Bet, let's do it.",
                 "Say less, bet.","Bet I'm on my way.",
                 "Bet, we're all in.","Alright bet, see you then."]},
    {"term":"slaps",       "normalized":"sounds excellent","category":"positive_sentiment","era":"2018",
     "definition":"sounds really good (usually about music)",
     "examples":["This track slaps.","That new album slaps hard.",
                 "His old songs still slap.","That bassline slaps.",
                 "Every song on this album slaps.","It just slaps, no other way to say it.",
                 "This playlist slaps from start to finish.","That slaps different at night."]},
    {"term":"bussin",      "normalized":"extremely good","category":"positive_sentiment","era":"2020",
     "definition":"extremely good, often about food",
     "examples":["This food is bussin.","The chicken is bussin fr.",
                 "That recipe was absolutely bussin.","Her cooking is always bussin.",
                 "Bussin every single time.","The pizza was bussin tonight.",
                 "That curry is genuinely bussin.","Bussin sandwiches at that spot."]},
    {"term":"rizz",        "normalized":"charm/charisma","category":"social_skill",     "era":"2022",
     "definition":"natural charm or ability to attract others",
     "examples":["He's got serious rizz.","That man has no rizz.",
                 "Her rizz is unmatched.","Rizz activated immediately.",
                 "Natural rizz is rare.","He walked in with rizz.",
                 "Pure rizz from start to finish.","She's got rizz for days."]},
    {"term":"mid",         "normalized":"mediocre","category":"negative_sentiment",     "era":"2021",
     "definition":"average, mediocre, unremarkable",
     "examples":["That movie was mid.","The food was mid honestly.",
                 "Why is everyone hyping this mid show?","His album is mid.",
                 "Mid performance from start to finish.","Not bad but honestly mid.",
                 "Completely mid experience.","The concert was surprisingly mid."]},
    {"term":"sus",         "normalized":"suspicious","category":"behavior_descriptor",  "era":"2020",
     "definition":"suspicious or acting suspiciously",
     "examples":["That's kinda sus ngl.","He's acting sus.",
                 "That move was sus.","Very sus behavior.",
                 "Something about this feels sus.","Why is he so sus?",
                 "Sus from the beginning.","She was sus the whole time."]},
    {"term":"simp",        "normalized":"excessively devoted person","category":"relationship","era":"2019",
     "definition":"someone who goes to extreme lengths for a romantic interest",
     "examples":["Stop simping for her.","He's a total simp.",
                 "I would simp for that actress.","Full simp mode activated.",
                 "He simps for anyone who's nice.","Simp behavior detected.",
                 "She caught him simping online.","Don't simp, have self respect."]},
    {"term":"ghosting",    "normalized":"suddenly ignoring","category":"relationship",  "era":"2015",
     "definition":"cutting off all communication suddenly",
     "examples":["She ghosted me after our date.","Getting ghosted hurts.",
                 "He started ghosting her.","Ghosted without explanation.",
                 "Tired of being ghosted.","She ghosted the whole friend group.",
                 "Why do people ghost?","He ghosted her after three months."]},
    {"term":"situationship","normalized":"undefined relationship","category":"relationship","era":"2022",
     "definition":"an undefined romantic arrangement more than friendship but less than a relationship",
     "examples":["We're in a situationship.","I hate situationships.",
                 "How do I leave a situationship?","Stuck in a situationship.",
                 "Situationships are draining.","She ended the situationship.",
                 "A situationship with no labels.","Situationship turned into something real."]},
    {"term":"talking stage","normalized":"early dating phase","category":"relationship", "era":"2020",
     "definition":"the phase before officially dating",
     "examples":["We're in the talking stage.","The talking stage is exhausting.",
                 "He passed the talking stage.","Stuck in the talking stage forever.",
                 "Skipped the talking stage entirely.","The talking stage went well.",
                 "She hates the talking stage.","Talking stage for too long now."]},
    {"term":"ick",         "normalized":"sudden repulsion","category":"relationship",   "era":"2022",
     "definition":"a sudden feeling of disgust toward a romantic interest",
     "examples":["He gave her the ick.","That habit is such an ick.",
                 "I got the ick from him immediately.","The ick hit out of nowhere.",
                 "Minor thing gave her the ick.","Nothing kills attraction like the ick.",
                 "He gave everyone the ick.","She caught the ick instantly."]},
    {"term":"red flag",    "normalized":"warning sign","category":"relationship",       "era":"2020",
     "definition":"a warning sign of problematic behavior",
     "examples":["That's a major red flag.","He's walking red flags.",
                 "Ignoring the red flags again.","Red flags everywhere.",
                 "She saw the red flags too late.","Red flag behavior from day one.",
                 "Collecting red flags like trophies.","The biggest red flag I've seen."]},
    {"term":"green flag",  "normalized":"positive sign","category":"relationship",      "era":"2021",
     "definition":"a positive indicator of good character",
     "examples":["Him cooking is such a green flag.","She's all green flags.",
                 "That's a green flag honestly.","Pure green flag energy.",
                 "Green flag behavior from the start.","Every interaction is a green flag.",
                 "He gave off green flag vibes.","Green flag partner for sure."]},
    {"term":"clout",       "normalized":"social influence","category":"social_media",   "era":"2016",
     "definition":"social influence or fame, especially online",
     "examples":["She's chasing clout.","He has major clout online.",
                 "Doing it for the clout.","Clout-chasing at its finest.",
                 "Built clout from scratch.","Sold her values for clout.",
                 "No clout, just talent.","Clout means nothing without substance."]},
    {"term":"stan",        "normalized":"obsessive fan","category":"fandom",            "era":"2017",
     "definition":"to be an obsessive fan; coined from Eminem's song",
     "examples":["I stan her forever.","They stan that band hard.",
                 "Twitter stans are intense.","Stan culture can be toxic.",
                 "She stans every project he drops.","He went from fan to stan quickly.",
                 "The stans defended her online.","Full stan mode."]},
    {"term":"tea",         "normalized":"gossip","category":"social_media",             "era":"2017",
     "definition":"gossip or interesting information",
     "examples":["Spill the tea!","There's tea about her.",
                 "The tea on this situation is wild.","Hot tea incoming.",
                 "Who's got the tea?","The tea spilled itself.",
                 "No tea no shade but...","She came with all the tea."]},
    {"term":"receipts",    "normalized":"evidence/proof","category":"truth_assertion",  "era":"2016",
     "definition":"proof or evidence, often screenshots",
     "examples":["She has the receipts.","Show me the receipts.",
                 "I kept all the receipts.","Receipts don't lie.",
                 "He had receipts for everything.","Drop the receipts then.",
                 "She pulled up the receipts.","No receipts, no credibility."]},
    {"term":"cancel culture","normalized":"public boycotting","category":"social_act",  "era":"2018",
     "definition":"the phenomenon of withdrawing support from public figures for offensive behavior",
     "examples":["Cancel culture went too far this time.","He survived cancel culture.",
                 "Cancel culture has no memory.","She spoke about cancel culture.",
                 "Cancel culture is complicated.","Victims of cancel culture speak out.",
                 "He thrived after cancel culture tried him.","Cancel culture rarely changes minds."]},
    {"term":"woke",        "normalized":"socially aware","category":"social_awareness", "era":"2014",
     "definition":"alert to social injustices",
     "examples":["He's very woke.","Stay woke.","Some find the term woke overused.",
                 "Woke politics divide people.","She's genuinely woke not performatively.",
                 "Woke culture debates continue.","Being woke isn't a bad thing.",
                 "The term woke has been weaponized."]},
    {"term":"deadass",     "normalized":"seriously","category":"truth_assertion",       "era":"2015",
     "definition":"completely serious; for real",
     "examples":["I deadass left without telling anyone.","Deadass this is the best.",
                 "Are you deadass right now?","Deadass I saw him yesterday.",
                 "She deadass did not care.","Deadass the best meal ever.",
                 "I'm deadass confused right now.","Deadass thought she was joking."]},
    {"term":"on god",      "normalized":"I swear","category":"truth_assertion",         "era":"2018",
     "definition":"I swear to God; used to emphasize sincerity",
     "examples":["On god that was crazy.","I missed you on god.",
                 "On god she said that.","That was painful on god.",
                 "On god this song is perfect.","On god I'm never doing that again.",
                 "She was crying on god.","On god best night of my life."]},
    {"term":"bruh",        "normalized":"dude/wow","category":"exclamation",            "era":"2015",
     "definition":"exclamation of disbelief, shock, or disappointment",
     "examples":["Bruh that was wild.","Bruh moment incoming.",
                 "Bruh why would you do that.","Bruh I can't believe it.",
                 "Bruh the timing.","Bruh she actually said it.",
                 "Bruh this is too much.","He just said bruh and walked away."]},
    {"term":"flex",        "normalized":"show off","category":"social_act",             "era":"2016",
     "definition":"to show off possessions, abilities, or status",
     "examples":["He's flexing his new car.","Stop flexing on us.",
                 "That's a flex.","Flexing without effort.",
                 "She flexed her promotion all week.","The ultimate flex.",
                 "Quiet flex hits different.","He flexed and nobody cared."]},
    {"term":"drip",        "normalized":"stylish outfit","category":"fashion",          "era":"2018",
     "definition":"fashionable and stylish appearance",
     "examples":["His drip is immaculate.","Check the drip.",
                 "She got drip for days.","Full drip today.",
                 "Drip too hard to ignore.","Drip from head to toe.",
                 "The drip was undeniable.","New drip dropped."]},
    {"term":"doomscrolling","normalized":"endlessly browsing bad news","category":"digital_behavior","era":"2020",
     "definition":"obsessively scrolling through negative news",
     "examples":["I was doomscrolling until 2am.","Stop doomscrolling.",
                 "Doomscrolling is ruining my mood.","She admitted to doomscrolling daily.",
                 "Doomscrolling anxiety is real.","He deleted the app to stop doomscrolling.",
                 "I doomscrolled for three hours.","Doomscrolling before bed is terrible."]},
    {"term":"delulu",      "normalized":"delusional","category":"behavior_descriptor",  "era":"2023",
     "definition":"being delusional, often in a self-aware or humorous way",
     "examples":["She's fully delulu about him.","I'm being delulu thinking he'll text.",
                 "Delulu is the solulu.","Delulu fan theories.",
                 "She's self-aware about being delulu.","Peak delulu behavior.",
                 "Delulu mindset manifested results.","He's deeply delulu about his ex."]},
    {"term":"NPC",         "normalized":"mindless person","category":"insult",          "era":"2022",
     "definition":"acts robotically or without original thought; non-player character",
     "examples":["He's such an NPC.","Stop being an NPC.",
                 "That influencer is literally an NPC.","NPC behavior detected.",
                 "She went full NPC mode.","NPC crowd at that rally.",
                 "Don't be an NPC, think for yourself.","The NPC energy is strong."]},
    {"term":"touch grass",  "normalized":"go outside","category":"advice",             "era":"2021",
     "definition":"advice to log off and experience reality",
     "examples":["Bro needs to touch grass.","Touch grass before commenting.",
                 "Some of y'all need to touch grass.","She told him to touch grass.",
                 "Touch grass challenge: accepted.","I touched grass and felt better.",
                 "No instead of touching grass he posted more.","Touch grass, it helps."]},
    {"term":"W",           "normalized":"win/victory","category":"positive_sentiment",  "era":"2018",
     "definition":"a win or positive outcome",
     "examples":["That's a W moment.","Taking Ws all day.",
                 "Absolute W from him.","W after W this week.",
                 "Major W for the team.","She secured the W.",
                 "That was a W decision.","W move honestly."]},
    {"term":"L",           "normalized":"loss/failure","category":"negative_sentiment", "era":"2018",
     "definition":"a loss or negative outcome",
     "examples":["He took a massive L.","Don't take that L.",
                 "That decision was an L.","Ls keep adding up.",
                 "She took a quiet L.","Biggest L of the year.",
                 "He accepted the L gracefully.","Another L on the scoreboard."]},
    {"term":"based",       "normalized":"admirably authentic","category":"positive_sentiment","era":"2020",
     "definition":"acting authentically without caring about others' opinions",
     "examples":["That take is based honestly.","He's so based for saying that.",
                 "Based response ngl.","Based and true.",
                 "She gave a based answer.","Most based person in the room.",
                 "That was completely based.","Unpopular but based opinion."]},
    {"term":"lowkey",      "normalized":"somewhat/quietly","category":"degree_modifier","era":"2014",
     "definition":"subtly or secretly; to a moderate degree",
     "examples":["I lowkey love this song.","He's lowkey the best player.",
                 "I'm lowkey nervous about tomorrow.","Lowkey obsessed with this show.",
                 "She lowkey hates it.","Lowkey one of the best decisions I made.",
                 "He's lowkey funny.","Lowkey crying at this movie."]},
    {"term":"highkey",     "normalized":"very much/openly","category":"degree_modifier","era":"2016",
     "definition":"openly; to a high degree",
     "examples":["I highkey want to go.","She highkey loves him.",
                 "That is highkey annoying.","Highkey obsessed.",
                 "He highkey cried at the movie.","Highkey better than expected.",
                 "I highkey recommend this place.","Highkey stressed about this exam."]},
    {"term":"ngl",         "normalized":"not going to lie","category":"truth_assertion","era":"2015",
     "definition":"not gonna lie; signals honest admission",
     "examples":["Ngl that movie was bad.","Ngl I was scared.",
                 "That was hard ngl.","Ngl I enjoyed every minute.",
                 "Ngl she was right.","That hit different ngl.",
                 "Ngl this is my comfort show.","Ngl I cried a little."]},
    {"term":"fr",          "normalized":"for real","category":"truth_assertion",        "era":"2016",
     "definition":"for real; emphasizes sincerity",
     "examples":["This food is bussin fr.","Fr though that was insane.",
                 "I missed you fr.","Fr the best night ever.",
                 "She was amazing fr.","That song slaps fr.",
                 "Fr I can't stop laughing.","That's wild fr."]},
    {"term":"glow up",     "normalized":"positive transformation","category":"transformation","era":"2013",
     "definition":"a significant positive transformation",
     "examples":["She had a major glow up.","That city had a glow up.",
                 "Waiting for my glow up.","His glow up was unexpected.",
                 "Glow up era confirmed.","That school had a glow up.",
                 "Post-breakup glow up incoming.","Whole team had a glow up."]},
    {"term":"era",         "normalized":"personal life phase","category":"life_phase",  "era":"2022",
     "definition":"a defined phase or aesthetic period in someone's life",
     "examples":["I'm in my villain era.","She's in her healing era.",
                 "This is your growth era.","Entering my unbothered era.",
                 "Soft life era activated.","He's in his redemption era.",
                 "Main character era starting now.","Full glam era, no apologies."]},
    {"term":"vibe check",  "normalized":"assess the mood","category":"social_act",      "era":"2019",
     "definition":"assessing whether someone or something has the right energy",
     "examples":["This place failed the vibe check.","He passed the vibe check.",
                 "Random vibe check!","Vibe check: failed.",
                 "She ran a vibe check on him.","Vibe check before entering.",
                 "The vibe check was instant.","We do a vibe check on everyone."]},
    {"term":"slay",        "normalized":"perform impressively","category":"praise",     "era":"2013",
     "definition":"to look or perform impressively",
     "examples":["She slayed that performance.","Slay queen!",
                 "You're slaying today.","He slayed that interview.",
                 "She slayed every look.","Slaying without even trying.",
                 "Absolute slay energy.","Slay differently every day."]},
    {"term":"ate",         "normalized":"performed excellently","category":"praise",    "era":"2020",
     "definition":"to do something perfectly; left nothing to improve",
     "examples":["She ate that performance.","He absolutely ate that verse.",
                 "You ate and left no crumbs.","She ate the whole runway.",
                 "Ate that speech.","He ate every scene.",
                 "She just ate it completely.","Ate that project."]},
    {"term":"left no crumbs","normalized":"left nothing to improve","category":"praise","era":"2021",
     "definition":"performed so well nothing is left to critique",
     "examples":["She left no crumbs on that stage.","That verse left no crumbs.",
                 "Ate and left no crumbs.","Zero crumbs left.",
                 "She left zero crumbs.","Came, slayed, left no crumbs.",
                 "He left no crumbs at all.","No crumbs, just greatness."]},
    {"term":"main character","normalized":"acting as protagonist","category":"social_role","era":"2020",
     "definition":"acting as though you are the central hero of your own story",
     "examples":["She's such a main character.","Living your main character era.",
                 "That main character energy.","He's got main character syndrome.",
                 "Full main character mode.","She walks in like a main character.",
                 "Main character behavior again.","Not the main character he thinks he is."]},
    {"term":"understood the assignment","normalized":"performed perfectly","category":"praise","era":"2021",
     "definition":"meeting the moment exactly as required",
     "examples":["She understood the assignment at that gala.","This outfit understood the assignment.",
                 "He understood the assignment tonight.","Fully understood the assignment.",
                 "The whole cast understood the assignment.","Understood the assignment, no notes.",
                 "She understood the assignment and then some.","The team understood the assignment."]},
    {"term":"it's giving",  "normalized":"it reminds me of","category":"descriptor",   "era":"2021",
     "definition":"gives off the vibe or energy of something",
     "examples":["That fit is giving royalty.","This place is giving 90s vibes.",
                 "His energy is giving villain arc.","It's giving old money.",
                 "It's giving chaos.","It's giving summer romance.",
                 "The decor is giving maximalism.","It's giving main character moment."]},
    {"term":"hits different","normalized":"feels uniquely special","category":"positive_sentiment","era":"2019",
     "definition":"has a unique quality, often context-dependent",
     "examples":["Coffee hits different in the morning.","Music hits different at 3am.",
                 "Rain hits different when you're sad.","This song hits different now.",
                 "Everything hits different after that.","It just hits different in winter.",
                 "Hits different when you're homesick.","That movie hits different the second time."]},
    {"term":"rent free",   "normalized":"always on my mind","category":"mental_state",  "era":"2020",
     "definition":"occupying your thoughts constantly without invitation",
     "examples":["That movie lives rent free in my head.","She's rent free.",
                 "This song is rent free now.","He's been living rent free for weeks.",
                 "That scene is rent free in my brain.","Rent free and I can't evict it.",
                 "That comment is rent free.","She lives rent free in his mind."]},
    {"term":"periodt",     "normalized":"period/end of discussion","category":"emphasis","era":"2019",
     "definition":"emphasizing a final, undeniable statement",
     "examples":["She's the best, periodt.","No debate about it, periodt.",
                 "That's facts periodt.","Periodt, no further questions.",
                 "Case closed periodt.","She said it, periodt.",
                 "Best album of the year, periodt.","Periodt and I stand by it."]},
    {"term":"caught feelings","normalized":"developed romantic feelings","category":"relationship","era":"2015",
     "definition":"unexpectedly developing romantic feelings",
     "examples":["He caught feelings fast.","She caught feelings and panicked.",
                 "Don't catch feelings at a party.","He denied catching feelings.",
                 "Caught feelings she didn't expect.","She caught feelings overnight.",
                 "He caught feelings too early.","Caught feelings for someone unavailable."]},
    {"term":"gassed",      "normalized":"overly hyped/flattered","category":"positive_sentiment","era":"2018",
     "definition":"to be very excited or excessively complimented",
     "examples":["He was gassed after the win.","Don't gas her up too much.",
                 "She was gassed by all the praise.","Gassed up on compliments.",
                 "The crowd was gassed.","He was gassed by the feedback.",
                 "Too gassed to be humble.","She got gassed and went overboard."]},
    {"term":"clapped back","normalized":"responded sharply","category":"social_act",   "era":"2017",
     "definition":"to respond sharply or wittily to an attack",
     "examples":["She clapped back perfectly.","He clapped back on Twitter.",
                 "That clap back was savage.","She clapped back with receipts.",
                 "Didn't hesitate to clap back.","He clapped back and won.",
                 "Epic clap back moment.","She clapped back immediately."]},
    {"term":"doomscrolling","normalized":"endlessly browsing bad news","category":"digital_behavior","era":"2020",
     "definition":"obsessively scrolling negative news content",
     "examples":["I was doomscrolling until 2am.","Stop doomscrolling.",
                 "Doomscrolling is ruining my mood.","She admitted to doomscrolling.",
                 "Doomscrolling before bed is terrible.","I doomscrolled for hours.",
                 "Doomscrolling causes anxiety.","He deleted apps to stop doomscrolling."]},
    {"term":"main character energy","normalized":"protagonist energy","category":"social_role","era":"2021",
     "definition":"carrying oneself as the central figure in a story",
     "examples":["She walks in with main character energy.","Full main character energy today.",
                 "Living that main character energy.","He has main character energy for sure.",
                 "Main character energy on the dance floor.","Pure main character energy.",
                 "You can feel the main character energy.","She's radiating main character energy."]},
    {"term":"unalive",     "normalized":"die/kill (euphemism)","category":"euphemism",  "era":"2021",
     "definition":"euphemism to bypass content moderation filters",
     "examples":["That jump scare almost unalived me.","He tried to unalive the villain.",
                 "I nearly unalived myself laughing.","The plot tried to unalive the hero.",
                 "That rollercoaster almost unalived me.","She unalived her character in the game.",
                 "I unalived my sim accidentally.","The meme almost unalived me."]},
    {"term":"caught in 4K","normalized":"caught red-handed","category":"exposure",     "era":"2020",
     "definition":"caught doing something undeniable, as if on high-definition camera",
     "examples":["He was caught in 4K cheating.","She got caught in 4K lying.",
                 "Camera caught him in 4K.","Caught in 4K with no excuse.",
                 "Caught in 4K and no response.","The receipts caught her in 4K.",
                 "Caught in 4K mid-lie.","He was caught in 4K doing the most."]},
    {"term":"vibe",        "normalized":"atmosphere/feeling","category":"descriptor",   "era":"2015",
     "definition":"the general mood or feeling of a place or person",
     "examples":["This place has a great vibe.","The whole vibe is off today.",
                 "She gives good vibes.","The vibe at the party was electric.",
                 "Terrible vibe from him.","Vibe is immaculate tonight.",
                 "The vibe shifted suddenly.","Good vibe only zone."]},
    {"term":"vibes",       "normalized":"good energy","category":"positive_sentiment",  "era":"2016",
     "definition":"positive energy or atmosphere",
     "examples":["These are the vibes.","Only good vibes today.",
                 "Summer vibes all day.","The vibes are immaculate.",
                 "Sending you good vibes.","These vibes are unmatched.",
                 "Full good vibes.","The vibes are perfect here."]},
    {"term":"no vibes",    "normalized":"bad energy","category":"negative_sentiment",   "era":"2018",
     "definition":"an absence of positive energy",
     "examples":["That place has no vibes.","He's giving no vibes.",
                 "No vibes from that team.","Absolutely no vibes today.",
                 "The party had no vibes at all.","This city has no vibes.",
                 "No vibes at that event.","She's giving no vibes lately."]},
    {"term":"not it",      "normalized":"not good/wrong","category":"negative_sentiment","era":"2019",
     "definition":"something that is not right or not acceptable",
     "examples":["That outfit is not it.","His attitude is not it.",
                 "The energy in here is not it.","That response was not it.",
                 "The vibe is not it today.","Not it, try again.",
                 "That plan is not it.","The color combo is not it."]},
    {"term":"it",          "normalized":"exactly right","category":"positive_sentiment","era":"2021",
     "definition":"something that is exactly right or perfect",
     "examples":["That look? It.","She walked in and she was it.",
                 "The energy is it.","This song is it.",
                 "The fit is it honestly.","It and nothing else.",
                 "She's it and she knows it.","The vibe is it."]},
    {"term":"lowkey snack","normalized":"unexpectedly attractive","category":"compliment","era":"2018",
     "definition":"someone who is attractively unexpectedly",
     "examples":["He's lowkey a snack.","She's a lowkey snack honestly.",
                 "That professor is lowkey a snack.","Lowkey snack with great energy.",
                 "He's a lowkey snack and doesn't know it.","Lowkey snack no cap.",
                 "She's a lowkey snack and way out of your league.","Lowkey snack alert."]},
    {"term":"no thoughts head empty","normalized":"mentally blank","category":"humor",  "era":"2020",
     "definition":"state of having no active thoughts",
     "examples":["No thoughts head empty after that exam.","Me at 3am: no thoughts head empty.",
                 "No thoughts head empty mode activated.","Pure no thoughts head empty energy.",
                 "She went no thoughts head empty.","No thoughts head empty all weekend.",
                 "He's operating on no thoughts head empty.","No thoughts head empty and thriving."]},
    {"term":"understood",  "normalized":"I see/acknowledged","category":"agreement",    "era":"2021",
     "definition":"sarcastically or genuinely acknowledging a situation",
     "examples":["You don't like me? Understood.","She stood you up? Understood.",
                 "They cancelled? Understood.","You moved on? Understood.",
                 "He said nothing? Understood.","Understood, we're done here.",
                 "Understood, noted, moving on.","Message received, understood."]},
    {"term":"soft life",   "normalized":"comfortable/luxurious life","category":"lifestyle","era":"2022",
     "definition":"a life focused on comfort, ease, and avoiding stress",
     "examples":["She's living the soft life.","Soft life era activated.",
                 "Pursuing the soft life only.","Soft life is the only life.",
                 "He finally entered the soft life.","Soft life goals achieved.",
                 "Nothing but soft life from here.","Soft life and peace."]},
    {"term":"main character syndrome","normalized":"self-centeredness","category":"behavior_descriptor","era":"2021",
     "definition":"acting as if you are the most important person in every scenario",
     "examples":["He's got main character syndrome bad.","Main character syndrome is real.",
                 "She has full main character syndrome.","Main character syndrome kicked in.",
                 "He's suffering from main character syndrome.","Main character syndrome is exhausting to witness.",
                 "Classic main character syndrome.","She diagnosed him with main character syndrome."]},
    {"term":"villain era", "normalized":"phase of not caring about others","category":"life_phase","era":"2022",
     "definition":"a phase of prioritizing oneself without apology",
     "examples":["I'm in my villain era.","She entered her villain era.",
                 "Villain era activated, no mercy.","Full villain era mode.",
                 "His villain era lasted a summer.","Villain era: unbothered.",
                 "She warned everyone about her villain era.","Villain era is actually healing."]},
    {"term":"healing era", "normalized":"recovery phase","category":"life_phase",       "era":"2022",
     "definition":"a phase focused on emotional recovery and self-care",
     "examples":["She's in her healing era.","Healing era, no interruptions.",
                 "His healing era was quiet but productive.","Full healing era mode.",
                 "Healing era requires boundaries.","She documented her healing era.",
                 "Coming out of my healing era stronger.","Healing era above everything."]},
    {"term":"unbothered",  "normalized":"completely indifferent","category":"attitude",  "era":"2017",
     "definition":"completely unaffected by drama or negativity",
     "examples":["She's unbothered by the drama.","Living unbothered.",
                 "Completely unbothered today.","Unbothered and thriving.",
                 "She walked away unbothered.","Unbothered energy is rare.",
                 "He's been unbothered all week.","Unbothered queen."]},
    {"term":"the audacity","normalized":"unbelievable nerve","category":"exclamation",  "era":"2017",
     "definition":"expressing shock at someone's boldness or nerve",
     "examples":["The audacity of him to show up.","The audacity she has!",
                 "The absolute audacity.","I cannot believe the audacity.",
                 "The audacity to say that.","The audacity level is insane.",
                 "How does she have the audacity?","The audacity unmatched."]},
    {"term":"I can't even","normalized":"I'm overwhelmed","category":"exclamation",     "era":"2013",
     "definition":"an expression of being overwhelmed or lost for words",
     "examples":["I can't even with this situation.","I can't even right now.",
                 "She said that and I can't even.","I can't even process this.",
                 "I can't even, this is too funny.","I can't even with him.",
                 "I honestly can't even.","I can't even begin to explain."]},
    {"term":"snatched",    "normalized":"perfectly styled","category":"compliment",     "era":"2016",
     "definition":"perfectly shaped, toned, or styled",
     "examples":["Her waist is snatched.","That outfit is snatched.",
                 "She looks snatched tonight.","Completely snatched from head to toe.",
                 "Snatched in every way.","Her hair is snatched.",
                 "Body snatched, confidence snatched.","Snatched and she knows it."]},
    {"term":"serving",     "normalized":"presenting impressively","category":"praise",  "era":"2018",
     "definition":"presenting or delivering something impressively",
     "examples":["She is serving looks.","He's serving face right now.",
                 "Serving that energy all night.","She walked in serving.",
                 "Serving everything on that stage.","Serving nothing but excellence.",
                 "He's serving drama and I love it.","Serving and slaying."]},
    {"term":"body count",  "normalized":"number of romantic partners","category":"relationship","era":"2018",
     "definition":"the number of people one has been romantically or sexually involved with",
     "examples":["She asked about his body count.","Body count doesn't define you.",
                 "He lied about his body count.","Body count conversation got awkward.",
                 "Body count questions are weird.","She didn't reveal her body count.",
                 "Body count is personal information.","Body count shouldn't matter."]},
    {"term":"pick me",     "normalized":"attention-seeking by criticizing others","category":"behavior_descriptor","era":"2018",
     "definition":"someone who seeks validation by putting others down",
     "examples":["She's giving pick me energy.","Classic pick me behavior.",
                 "He's acting pick me.","The pick me vibes are strong.",
                 "She's a pick me and doesn't see it.","Pick me energy from the start.",
                 "He's evolved past the pick me stage.","Pick me behavior is exhausting."]},
    {"term":"caught feelings","normalized":"developed emotions","category":"relationship","era":"2015",
     "definition":"unexpectedly developing feelings",
     "examples":["He caught feelings fast.","She caught feelings and ran.",
                 "Caught feelings mid talking stage.","He caught feelings but denied it.",
                 "She caught feelings overnight.","Catching feelings was unexpected.",
                 "He admitted he caught feelings.","Caught feelings for the wrong one."]},
    {"term":"finesse",     "normalized":"manipulate cleverly","category":"social_act",  "era":"2016",
     "definition":"to obtain something through clever manipulation",
     "examples":["He finessed his way in.","She finessed a free upgrade.",
                 "The finesse was real.","Got finessed and didn't notice.",
                 "She finessed her way to the top.","He finessed a discount.",
                 "Finesse level: legendary.","Getting finessed is embarrassing."]},
    {"term":"pressed for time","normalized":"in a hurry","category":"urgency",          "era":"2014",
     "definition":"to be in a hurry",
     "examples":["I'm pressed for time today.","She was pressed for time.",
                 "Don't be pressed for time.","He's always pressed for time.",
                 "Pressed for time but still showed up.","She finished pressed for time.",
                 "We're pressed for time here.","Pressed for time on this project."]},
    {"term":"hot take",    "normalized":"controversial opinion","category":"opinion",   "era":"2016",
     "definition":"an opinion that is controversial or unpopular",
     "examples":["Hot take: pineapple belongs on pizza.","That's a hot take honestly.",
                 "Controversial hot take incoming.","She dropped a hot take.",
                 "His hot take divided the internet.","Hot take but I agree.",
                 "Unpopular hot take alert.","The hottest take in the thread."]},
    {"term":"living rent free","normalized":"always on my mind","category":"mental_state","era":"2020",
     "definition":"occupying thoughts constantly without effort",
     "examples":["That scene is living rent free.","She's living rent free in his mind.",
                 "That joke is living rent free.","Living rent free for months now.",
                 "He's living rent free after the breakup.","That clip is living rent free.",
                 "She's living rent free and doesn't even know.","Living rent free since 2020."]},
    {"term":"savage",      "normalized":"brutally honest/cool","category":"attitude",   "era":"2014",
     "definition":"being bold, brutally honest, or impressively fearless",
     "examples":["She's a straight savage.","That was a savage comeback.",
                 "Savage behavior at its finest.","He handled it like a savage.",
                 "Savage response with no apology.","Pure savage energy.",
                 "That savage reply broke the internet.","She's always been a savage."]},
    {"term":"snack",       "normalized":"attractive person","category":"compliment",    "era":"2017",
     "definition":"an attractive person",
     "examples":["He's a whole snack.","She's an absolute snack.",
                 "That new colleague is a snack.","Total snack alert.",
                 "He walked in looking like a snack.","She's a snack and she knows it.",
                 "Snack status confirmed.","He's been a snack since day one."]},
    {"term":"send it",     "normalized":"go for it","category":"encouragement",         "era":"2018",
     "definition":"to go all out; to do something without hesitation",
     "examples":["Just send it bro.","She said send it and jumped.",
                 "Send it and don't look back.","He sent it with no regrets.",
                 "Ready to send it.","Send it no matter what.",
                 "They said send it so we did.","Sent it and it worked."]},
    {"term":"and I oop",   "normalized":"oh no/surprising","category":"exclamation",    "era":"2019",
     "definition":"expression of shock or when caught off guard",
     "examples":["And I oop she said it.","And I oop that was unexpected.",
                 "He walked in and I oop.","And I oop, here we go.",
                 "The plot twist and I oop.","And I oop that hurt.",
                 "She said that and I oop.","And I oop, didn't see that coming."]},
    {"term":"sksksk",      "normalized":"excited/panicking noise","category":"exclamation","era":"2019",
     "definition":"an expression of excitement or nervousness, associated with VSCO culture",
     "examples":["Sksksk that's so funny!","She typed sksksk when she was excited.",
                 "Sksksk I can't believe it.","Sksksk the butterfly exhibit!",
                 "Sksksk she actually came.","Sksksk that scared me.",
                 "Sksksk this is wild.","Sksksk save the turtles."]},
    {"term":"understood the vibe","normalized":"got the atmosphere","category":"social_act","era":"2021",
     "definition":"correctly reading and matching the energy of a situation",
     "examples":["She understood the vibe immediately.","He understood the vibe and stayed quiet.",
                 "Everyone understood the vibe.","Understood the vibe without being told.",
                 "She understood the vibe at the party.","He understood the vibe and delivered.",
                 "They all understood the vibe.","She walked in and understood the vibe."]},
    {"term":"giving chaos","normalized":"projecting chaotic energy","category":"descriptor","era":"2022",
     "definition":"giving off uncontrolled, chaotic energy",
     "examples":["That meeting was giving chaos.","She's giving chaos today.",
                 "The whole plan is giving chaos.","Giving chaos but it worked.",
                 "He's fully giving chaos.","This schedule is giving chaos.",
                 "The vibes are giving chaos.","She walked in giving chaos."]},
    {"term":"ate that up",  "normalized":"loved it completely","category":"praise",     "era":"2021",
     "definition":"to consume or appreciate something completely",
     "examples":["The crowd ate that up.","She ate that narrative up.",
                 "He ate that performance up.","Fans ate that up immediately.",
                 "She ate that song up.","They ate every moment up.",
                 "The internet ate that up.","He ate every second of it up."]},
    {"term":"that's it that's the tweet","normalized":"that sums it up","category":"summary","era":"2019",
     "definition":"indicates that something is perfectly complete as stated",
     "examples":["Great coffee makes mornings better, that's it that's the tweet.",
                 "She's talented and humble, that's it that's the tweet.",
                 "Be kind, that's it that's the tweet.",
                 "Rain is peaceful, that's it that's the tweet.",
                 "Dogs are better than people, that's it that's the tweet.",
                 "Love who you love, that's it that's the tweet.",
                 "Sleep is self-care, that's it that's the tweet.",
                 "That's it that's the tweet."]},
    {"term":"ratio",       "normalized":"received more criticism than support","category":"social_media","era":"2019",
     "definition":"when a reply gets more engagement than the original post, signaling disapproval",
     "examples":["That tweet got ratioed hard.","The ratio on that post is brutal.",
                 "He got ratioed within minutes.","She ratioed him into oblivion.",
                 "Ratioed and rightfully so.","The ratio tells the real story.",
                 "His post got ratioed instantly.","Ratioed before she could delete it."]},
    {"term":"it do be like that","normalized":"that's just how it is","category":"acceptance","era":"2018",
     "definition":"resigned acknowledgment that something is what it is",
     "examples":["It do be like that sometimes.","It do be like that though.",
                 "Got rejected? It do be like that.","It do be like that with friends.",
                 "It do be like that at work.","It do be like that no cap.",
                 "Lost everything? It do be like that.","It do be like that fr."]},
    {"term":"lowkey highkey","normalized":"both subtly and openly","category":"degree_modifier","era":"2017",
     "definition":"used humorously to mean both subtle and obvious",
     "examples":["I'm lowkey highkey obsessed.","Lowkey highkey in love with this show.",
                 "She's lowkey highkey the funniest.","Lowkey highkey terrified.",
                 "I'm lowkey highkey proud of this.","Lowkey highkey impressed.",
                 "Lowkey highkey crying at this.","Lowkey highkey she's right."]},
    {"term":"caught in her feelings","normalized":"overwhelmed by emotions","category":"emotion","era":"2016",
     "definition":"being overwhelmed by one's own emotions",
     "examples":["She was caught in her feelings all night.","He got caught in his feelings.",
                 "Caught in her feelings after the song.","He's caught in his feelings again.",
                 "She got caught in her feelings and cried.","Caught in her feelings, no shame.",
                 "Being caught in your feelings is okay.","She was caught in her feelings for days."]},
    {"term":"sending me",  "normalized":"making me laugh uncontrollably","category":"humor","era":"2020",
     "definition":"causing someone to laugh uncontrollably",
     "examples":["This video is sending me.","He's sending me with those jokes.",
                 "The comments are sending me.","She's sending me every day.",
                 "That screenshot is sending me.","They're sending me, I can't stop.",
                 "This show is sending me.","He's been sending me all week."]},
    {"term":"core memory",  "normalized":"unforgettable memory","category":"nostalgia", "era":"2021",
     "definition":"a deeply meaningful memory, from Pixar's 'Inside Out'",
     "examples":["That trip was a core memory.","She made a core memory today.",
                 "Core memory just unlocked.","That hug is a core memory.",
                 "Their first date was a core memory.","Core memory activated.",
                 "He gave her a core memory.","That sunrise was a core memory."]},
    {"term":"the moment",  "normalized":"the peak moment","category":"praise",          "era":"2022",
     "definition":"a peak, iconic or significant occurrence",
     "examples":["That performance was the moment.","She gave us the moment.",
                 "He created the moment of the night.","The moment we all needed.",
                 "That was the moment of the year.","She had the moment.",
                 "The moment happened and we weren't ready.","He is the moment."]},
    {"term":"shift",       "normalized":"energy change","category":"descriptor",        "era":"2022",
     "definition":"a noticeable change in energy or attitude",
     "examples":["I feel a shift coming.","The energy shift was real.",
                 "Major shift in the room.","She caused a shift.",
                 "There was a shift after he spoke.","The shift in her attitude was clear.",
                 "The shift hit different.","Everyone felt the shift."]},
    {"term":"we move",     "normalized":"we continue forward","category":"attitude",    "era":"2021",
     "definition":"moving past a setback without dwelling on it",
     "examples":["Lost the game? We move.","She stood him up? We move.",
                 "Plan fell apart? We move.","We move, no looking back.",
                 "Rejected? We move.","We move and we grow.",
                 "Bad day? We move.","We move, there's no other option."]},
    {"term":"let him cook","normalized":"let him finish/wait and see","category":"advice","era":"2022",
     "definition":"let someone continue what they're doing without interruption",
     "examples":["Let him cook, he's onto something.","Let him cook before judging.",
                 "Everyone doubted him, I said let him cook.","She said let him cook and she was right.",
                 "Let him cook, it's not done yet.","They didn't let him cook.",
                 "Let him cook and watch what happens.","Just let him cook."]},
    {"term":"understood the room","normalized":"read the situation correctly","category":"social_skill","era":"2021",
     "definition":"correctly reading the energy and expectations of a situation",
     "examples":["She understood the room immediately.","He walked in and understood the room.",
                 "They understood the room and delivered.","She always understands the room.",
                 "He failed to understand the room.","Understanding the room is a skill.",
                 "She understood the room better than anyone.","He finally understood the room."]},
    {"term":"ate the whole runway","normalized":"dominated the fashion show","category":"fashion","era":"2022",
     "definition":"to completely dominate a fashion moment",
     "examples":["She ate the whole runway.","He ate the runway with that look.",
                 "She came and ate the runway alive.","That model ate the whole runway.",
                 "She ate the runway and the after party.","They all ate the runway.",
                 "She ate the runway effortlessly.","She ate the whole runway no crumbs."]},
    {"term":"that's lowkey fire","normalized":"that's subtly excellent","category":"positive_sentiment","era":"2019",
     "definition":"something that is quietly excellent",
     "examples":["That song is lowkey fire.","His cooking is lowkey fire.",
                 "That show is lowkey fire honestly.","Lowkey fire but nobody talks about it.",
                 "That verse is lowkey fire.","She said it's lowkey fire and she's right.",
                 "This album is lowkey fire.","Lowkey fire the whole way through."]},
    {"term":"manifesting",  "normalized":"wishing/visualizing into reality","category":"belief","era":"2020",
     "definition":"the practice of attracting things into your life through positive thought",
     "examples":["I'm manifesting a new job.","She's manifesting her dream life.",
                 "Manifesting good things only.","He's big on manifesting.",
                 "Manifesting and it's working.","She manifested that promotion.",
                 "Manifesting your way through life.","Manifesting the best summer ever."]},
    {"term":"living my best life","normalized":"enjoying life fully","category":"lifestyle","era":"2016",
     "definition":"experiencing life at its best",
     "examples":["She's living her best life.","Living my best life on this vacation.",
                 "He's living his best life post-breakup.","Living my best life no cap.",
                 "She moved abroad and is living her best life.","Living best life, zero regrets.",
                 "Living my best life since leaving.","She's absolutely living her best life."]},
    {"term":"it's not giving","normalized":"it's not working","category":"negative_sentiment","era":"2022",
     "definition":"something is not delivering the intended effect",
     "examples":["That outfit is not giving what you think.","It's not giving.",
                 "The energy is not giving.","Sorry but the vibe is not giving.",
                 "Her performance is not giving.","The plot is not giving.",
                 "That attempt was not giving.","The presentation is not giving."]},
    {"term":"pressed for no reason","normalized":"upset without cause","category":"behavior_descriptor","era":"2020",
     "definition":"being upset or angry without a valid cause",
     "examples":["She's pressed for no reason.","He's pressed for no reason today.",
                 "Pressed for no reason as usual.","Why is he pressed for no reason?",
                 "Pressed for no reason online.","Getting pressed for no reason.",
                 "She stays pressed for no reason.","Pressed for no reason, ignore them."]},
    {"term":"understood assignment perfectly","normalized":"executed flawlessly","category":"praise","era":"2021",
     "definition":"performed or delivered exactly what was needed",
     "examples":["She understood the assignment perfectly.","He understood the assignment perfectly.",
                 "They understood the assignment perfectly.","The team understood the assignment perfectly.",
                 "She understood the assignment perfectly no notes.","He understood the assignment perfectly at the event.",
                 "Understood the assignment perfectly, every time.","She just understood the assignment perfectly."]},
    {"term":"pressed about it","normalized":"bothered by it","category":"negative_sentiment","era":"2018",
     "definition":"bothered or stressed about something",
     "examples":["He's pressed about it.","She's not pressed about it.",
                 "Why are you pressed about it?","I'm not pressed about it at all.",
                 "He's been pressed about it all day.","Not pressed about it, just curious.",
                 "She's super pressed about it.","He said he's not pressed about it."]},
    {"term":"era over",    "normalized":"phase has ended","category":"life_phase",       "era":"2023",
     "definition":"indicating that a particular phase of life has ended",
     "examples":["That era is over.","Soft era is over, villain mode on.",
                 "Era over, new chapter.","She declared that era over.",
                 "Era over, we're moving differently now.","He said that era is over.",
                 "Old era over, better era starting.","Era over and good riddance."]},
    {"term":"that ain't it chief","normalized":"that's not right","category":"negative_sentiment","era":"2018",
     "definition":"expressing strong disapproval",
     "examples":["That ain't it chief.","Sorry but that ain't it chief.",
                 "That answer? That ain't it chief.","He said it but that ain't it chief.",
                 "That plan? That ain't it chief.","That ain't it chief, try again.",
                 "That fashion choice ain't it chief.","That take ain't it chief."]},
    {"term":"the real ones","normalized":"true/loyal people","category":"loyalty",       "era":"2017",
     "definition":"referring to the genuinely loyal people in one's life",
     "examples":["The real ones know.","Shoutout to the real ones.",
                 "The real ones stayed.","She's one of the real ones.",
                 "The real ones show up.","Real ones don't need to be asked.",
                 "He's always been one of the real ones.","The real ones supported from day one."]},
    {"term":"glow different","normalized":"radiate uniquely","category":"positive_sentiment","era":"2022",
     "definition":"to radiate a unique or special energy",
     "examples":["She glows different today.","He glows different since then.",
                 "You just glow different.","She started glowing different.",
                 "Success makes you glow different.","She glows different post-breakup.",
                 "He just glows different now.","They glow different together."]},
    {"term":"hyped",       "normalized":"very excited","category":"positive_sentiment",  "era":"2015",
     "definition":"extremely excited or enthusiastic",
     "examples":["The crowd was hyped.","She's hyped about the trip.",
                 "He's hyped for the game.","I'm so hyped right now.",
                 "The team was hyped all week.","Hyped beyond belief.",
                 "She got hyped watching the trailer.","We were all hyped."]},
    {"term":"lowkey obsessed","normalized":"quietly very interested","category":"degree_modifier","era":"2017",
     "definition":"being strongly interested in something without admitting it openly",
     "examples":["I'm lowkey obsessed with this show.","She's lowkey obsessed with him.",
                 "Lowkey obsessed with this book.","He's lowkey obsessed and won't admit it.",
                 "I'm lowkey obsessed with the new album.","Lowkey obsessed for months.",
                 "She's lowkey obsessed with that café.","Lowkey obsessed and proud."]},
    {"term":"clout chasing","normalized":"seeking fame/attention","category":"social_media","era":"2017",
     "definition":"doing things solely to gain social media popularity",
     "examples":["He's clearly clout chasing.","Clout chasing never works long term.",
                 "She accused him of clout chasing.","Clout chasing at a funeral?",
                 "Clout chasing in every post.","Tired of clout chasing content.",
                 "He built real fans, not clout chasing.","Clout chasing generation."]},
    {"term":"the plot thickens","normalized":"things are getting complicated","category":"humor","era":"2019",
     "definition":"used when a situation becomes unexpectedly complicated or dramatic",
     "examples":["And now the plot thickens.","She showed up and the plot thickens.",
                 "Oh the plot thickens.","He texted back and the plot thickens.",
                 "Plot thickens every day.","The plot thickens with every reveal.",
                 "She left and the plot thickened.","The plot thickens again."]},
    {"term":"sleeping on",  "normalized":"underrating/ignoring","category":"social_act", "era":"2018",
     "definition":"failing to appreciate or notice something great",
     "examples":["Everyone is sleeping on this artist.","You're sleeping on this show.",
                 "The whole world was sleeping on him.","Don't sleep on this album.",
                 "They slept on her for years.","Why is everyone sleeping on this?",
                 "People sleeping on this gem.","She was being slept on for too long."]},
    {"term":"it's not that deep","normalized":"it's not serious","category":"dismissal", "era":"2016",
     "definition":"used to tell someone not to overthink something",
     "examples":["Relax, it's not that deep.","It's not that deep, just eat the pizza.",
                 "He made it deep but it's not that deep.","It's not that deep honestly.",
                 "They said it's not that deep and they were right.","Stop, it's not that deep.",
                 "It's not that deep, enjoy it.","She kept saying it's not that deep."]},
    {"term":"lowkey shook","normalized":"quietly shaken/surprised","category":"emotion", "era":"2018",
     "definition":"quietly or subtly surprised or shaken",
     "examples":["I'm lowkey shook by that reveal.","She's lowkey shook.",
                 "Lowkey shook after watching that.","He's lowkey shook and won't say it.",
                 "Lowkey shook by how good it was.","Lowkey shook every single episode.",
                 "I'm lowkey shook but okay.","Lowkey shook, won't lie."]},
    {"term":"shook",       "normalized":"shocked/surprised","category":"emotion",       "era":"2016",
     "definition":"shocked or profoundly surprised",
     "examples":["I was completely shook.","She was shook to her core.",
                 "He left everyone shook.","Shook and can't recover.",
                 "Absolutely shook by that ending.","She was shook after the news.",
                 "The whole class was shook.","Shook to say the least."]},
    {"term":"big yikes",   "normalized":"very embarrassing/awkward","category":"exclamation","era":"2019",
     "definition":"an expression of extreme secondhand embarrassment",
     "examples":["Big yikes from him today.","That speech was big yikes.",
                 "Big yikes all around.","She said that? Big yikes.",
                 "Big yikes for everyone involved.","He posted that? Big yikes.",
                 "The situation is big yikes.","Big yikes, nothing more to add."]},
    {"term":"yikes",       "normalized":"how embarrassing/awkward","category":"exclamation","era":"2015",
     "definition":"an expression of mild to moderate awkwardness or embarrassment",
     "examples":["Yikes that was awkward.","Yikes from me.","That answer was yikes.",
                 "She said yikes and walked away.","Yikes, didn't expect that.",
                 "The situation? Yikes.","He replied and it was yikes.",
                 "Yikes at that take."]},
    {"term":"iykyk",       "normalized":"if you know you know","category":"exclusivity","era":"2020",
     "definition":"inside knowledge; only relatable to those who've experienced it",
     "examples":["The best coffee spot in town, iykyk.","That song hits iykyk.",
                 "End of semester feeling iykyk.","Night drives hit different iykyk.",
                 "Rainy day playlist iykyk.","That class was brutal iykyk.",
                 "Midnight snack energy iykyk.","iykyk."]},
    {"term":"oomf",        "normalized":"one of my followers","category":"social_media","era":"2018",
     "definition":"'one of my followers' on Twitter/social media",
     "examples":["Oomf just posted something wild.","An oomf replied to my tweet.",
                 "Oomf is in their feels tonight.","My oomf is hilarious.",
                 "Oomf posted and I felt that.","An oomf DMed me.",
                 "Oomf uploaded a fire photo.","My oomf is having a rough day."]},
    {"term":"feral",       "normalized":"wildly unhinged/chaotic","category":"behavior_descriptor","era":"2020",
     "definition":"behaving in a wild or uncontrolled way, often humorously",
     "examples":["She went full feral after the news.","He's feral at parties.",
                 "Feral behavior from the entire group.","She's in feral mode today.",
                 "He's been feral since graduation.","Feral energy only.",
                 "Going feral in the comments.","She went feral and I loved it."]},
    {"term":"mother",      "normalized":"icon/queen","category":"praise",               "era":"2022",
     "definition":"a high compliment meaning iconic, the ultimate standard",
     "examples":["She is mother.","He is mother, no debate.",
                 "That performance? She is mother.","The queen, the mother.",
                 "She will always be mother.","Mother has arrived.",
                 "She is mother and we accept it.","He is mother, periodt."]},
    {"term":"ate her up",  "normalized":"criticized/defeated her","category":"competition","era":"2021",
     "definition":"to outperform or defeat someone completely",
     "examples":["She ate her up in the rap battle.","He ate him up in the debate.",
                 "She ate her up on stage.","The challenger ate the champion up.",
                 "She ate her up vocally.","He ate him up on camera.",
                 "She ate her up and left.","She got ate up in that round."]},
    {"term":"era check",   "normalized":"check which phase you're in","category":"life_phase","era":"2022",
     "definition":"assessing which personal phase or era you're currently in",
     "examples":["Era check: healing era.","Era check for everyone.",
                 "She did an era check and pivoted.","Era check time.",
                 "Era check: villain mode activated.","Era check says glam era.",
                 "Quick era check.","Era check: unbothered and winning."]},
    {"term":"pop off",     "normalized":"go all out/do great","category":"encouragement","era":"2018",
     "definition":"to perform exceptionally well; go wild",
     "examples":["She popped off in that game.","Pop off king!",
                 "He popped off this season.","Pop off, you deserve it.",
                 "The crowd popped off.","She popped off like nobody's business.",
                 "He popped off and shocked everyone.","Pop off and let them watch."]},
    {"term":"clout goggles","normalized":"seeing someone as attractive only for their fame","category":"relationship","era":"2018",
     "definition":"perceiving someone as more attractive due to their clout or fame",
     "examples":["She's wearing clout goggles.","Take off the clout goggles.",
                 "Clout goggles make people blind.","He was blinded by clout goggles.",
                 "The clout goggles are strong with that one.","She finally took off her clout goggles.",
                 "Clout goggles at their finest.","He was a victim of clout goggles."]},
]

# Remove any accidental duplicates by term
seen_terms = set()
SLANG_DEDUPED = []
for s in SLANG:
    if s["term"] not in seen_terms:
        seen_terms.add(s["term"])
        SLANG_DEDUPED.append(s)
SLANG = SLANG_DEDUPED

print(f"✅ Loaded {len(SLANG)} unique slang entries")

# ══════════════════════════════════════════════════════════
#  TEMPLATE AUGMENTATION
#  Generate extra sentences by combining term + templates
# ══════════════════════════════════════════════════════════

SUBJECT_PAIRS = [
    ("She","her"),("He","his"),("They","their"),("We","our"),
    ("I","my"),("The team","their"),("Everyone","their"),
    ("My friend","their"),("Her sister","her"),("His coach","his")
]

TEMPLATES = [
    lambda t,s,p: f"{s} said the vibe was giving {t}.",
    lambda t,s,p: f"{s} honestly think {t} is valid.",
    lambda t,s,p: f"People keep saying {t} but {s} disagree.",
    lambda t,s,p: f"{s} used '{t}' three times in one sentence.",
    lambda t,s,p: f"That whole situation was {t} fr.",
    lambda t,s,p: f"The comment section called it {t} and moved on.",
    lambda t,s,p: f"{s} are fully in the {t} era.",
    lambda t,s,p: f"The group chat went crazy over the {t} behavior.",
    lambda t,s,p: f"Nobody told {s} that {t} was the vibe.",
    lambda t,s,p: f"Everything about that moment screamed {t}.",
    lambda t,s,p: f"{s} dropped '{t}' and the crowd lost it.",
    lambda t,s,p: f"The whole energy was {t} and {s} loved it.",
    lambda t,s,p: f"When {s} walked in it was pure {t} energy.",
    lambda t,s,p: f"The internet called {s} {t} overnight.",
    lambda t,s,p: f"Nothing was more {t} than that performance.",
    lambda t,s,p: f"{s} have been on a {t} streak lately.",
    lambda t,s,p: f"Social media said it was {t} and they were right.",
    lambda t,s,p: f"{s} admitted the behavior was {t}.",
    lambda t,s,p: f"The whole vibe was giving {t} no cap.",
    lambda t,s,p: f"Someone called it {t} and everyone agreed.",
]

augmented_rows = []
aug_id = 0
for slang in SLANG:
    term = slang["term"]
    # pick up to 4 templates and 2 subject pairs
    selected_templates = random.sample(TEMPLATES, min(4, len(TEMPLATES)))
    selected_subjects  = random.sample(SUBJECT_PAIRS, 2)
    for tmpl in selected_templates:
        subj, pron = random.choice(selected_subjects)
        sentence = tmpl(term, subj, pron)
        augmented_rows.append({
            "aug_id": aug_id,
            "sentence": sentence,
            "slang_term": term,
            "normalized": slang["normalized"],
            "category": slang["category"],
            "era": slang["era"],
            "is_augmented": True,
        })
        aug_id += 1

print(f"✅ Generated {len(augmented_rows)} augmented sentences")

# ══════════════════════════════════════════════════════════
#  NEGATIVE EXAMPLES (non-slang sentences)
# ══════════════════════════════════════════════════════════

NON_SLANG_SENTENCES = [
    "The weather was pleasant this morning.","She submitted the report before the deadline.",
    "The meeting started exactly on time.","He purchased groceries at the local supermarket.",
    "The library opens at nine in the morning.","She completed her homework before dinner.",
    "The train arrived three minutes late.","He called his mother every Sunday.",
    "The conference was attended by two hundred people.","She enrolled in an online certification course.",
    "The professor handed back the graded assignments.","He finished reading the chapter before class.",
    "The annual report was published last quarter.","She scheduled a dentist appointment for next week.",
    "The team submitted their proposal by Friday.","He rearranged the furniture in his apartment.",
    "The recipe called for two cups of flour.","She updated her résumé with recent work experience.",
    "The seminar covered topics in behavioral economics.","He arrived at the airport two hours early.",
    "The construction will be completed by March.","She responded to all emails within one business day.",
    "The research paper was published in a peer-reviewed journal.","He attended the orientation session.",
    "The hospital reported a decrease in wait times.","She presented her findings to the board.",
    "The students gathered in the auditorium.","He printed the boarding pass the night before.",
    "The quarterly earnings exceeded expectations.","She joined the company three years ago.",
    "The water boils at one hundred degrees Celsius.","He verified the information before sharing it.",
    "The laboratory results came back negative.","She donated old clothing to the local shelter.",
    "The garden was maintained throughout the summer.","He reviewed the contract carefully.",
    "The documentary was well-received by critics.","She completed the survey in under five minutes.",
    "The package arrived two days ahead of schedule.","He organized the files alphabetically.",
    "The committee voted in favor of the proposal.","She graduated with honors from university.",
    "The bridge was closed for maintenance.","He returned the library books before the due date.",
    "The training session ran from nine to five.","She printed the presentation slides.",
    "The office relocated to a new building last year.","He paid his taxes before the deadline.",
    "The flowers bloomed earlier than usual this spring.","She drafted a follow-up email to the client.",
    "The curriculum was updated to include digital literacy.","He chose the scenic route for the drive.",
    "The software update was released on Tuesday.","She checked the weather forecast before packing.",
    "The meeting notes were distributed via email.","He replaced the light bulb in the kitchen.",
    "The scholarship application required three letters of recommendation.","She backed up her files to an external drive.",
    "The results indicated a significant improvement.","He registered for the fall semester courses.",
    "The festival attracted visitors from across the region.","She calculated the tip before splitting the bill.",
    "The announcement was made during the morning broadcast.","He confirmed his attendance via email.",
    "The clinic offers free health screenings on Fridays.","She selected the business class seat for comfort.",
    "The infrastructure project was approved by the city council.","He kept a daily journal for personal reflection.",
    "The museum exhibit opened to the public last weekend.","She handed in the assignment before the deadline.",
    "The interest rate was adjusted by the central bank.","He subscribed to the newsletter for industry news.",
    "The performance review was scheduled for next month.","She attended the parent-teacher conference.",
    "The warranty covers defects for up to two years.","He compared prices before making the purchase.",
    "The flight landed fifteen minutes ahead of schedule.","She filed the insurance claim promptly.",
    "The nutritionist recommended a balanced diet.","He organized a fundraiser for the local school.",
    "The university library has over one million books.","She saved her progress and closed the document.",
    "The plumber fixed the leaking faucet in the bathroom.","He sent the package via registered mail.",
    "The proposal outlined three potential solutions.","She passed her driving test on the first attempt.",
    "The power outage lasted approximately two hours.","He studied for the bar exam for six months.",
    "The new regulations took effect at the start of the year.","She prepared a detailed itinerary for the trip.",
    "The hospital staff worked overtime during the holidays.","He renewed his passport at the local office.",
    "The manager approved the budget for next quarter.","She cleaned out her email inbox completely.",
    "The survey results were compiled into a spreadsheet.","He measured the dimensions of the room.",
    "The committee reviewed the application carefully.","She installed the updated version of the software.",
    "The flight attendant demonstrated the safety procedures.","He calculated the total cost of the project.",
    "The maintenance team repaired the elevator within hours.","She kept the receipt for the return.",
    "The investor read the prospectus before committing funds.","He notified the team about the schedule change.",
    "The forecast predicted rain for the weekend.","She filed the documents in the correct folder.",
    "The technician diagnosed the issue remotely.","He made a list before going to the hardware store.",
    "The student took detailed notes during the lecture.","She arranged the chairs for the event.",
    "The application form required two forms of identification.","He tracked the shipment using the provided number.",
    "The employee handbook was updated last year.","She completed the compliance training module.",
    "The report compared data from three consecutive years.","He measured the ingredients precisely.",
    "The landlord responded to the maintenance request within a day.","She returned the call during business hours.",
    "The budget proposal was reviewed by the finance team.","He attended the quarterly review meeting.",
    "The architect submitted the revised blueprints.","She informed the clients about the delay.",
    "The driver followed the GPS instructions carefully.","He stored the documents securely online.",
]

neg_rows = []
for i, sent in enumerate(NON_SLANG_SENTENCES):
    neg_rows.append({
        "sentence_id": i,
        "sentence": sent,
        "has_slang": False,
        "slang_term": "",
        "era": "N/A",
        "category": "no_slang",
    })

print(f"✅ Generated {len(neg_rows)} negative (non-slang) examples")

# ══════════════════════════════════════════════════════════
#  MULTI-SLANG SENTENCES
#  Sentences containing 2 or more slang terms
# ══════════════════════════════════════════════════════════

MULTI_SLANG = [
    {"sentence":"No cap she was slaying and everyone was shook.",
     "terms":["no cap","slaying","shook"],"era":"2020"},
    {"sentence":"Lowkey her fit was fire and the crowd was hyped.",
     "terms":["lowkey","fire","hyped"],"era":"2019"},
    {"sentence":"Fr bro the vibe was lit and everyone was bussin.",
     "terms":["fr","lit","bussin"],"era":"2020"},
    {"sentence":"She understood the assignment and served no crumbs, periodt.",
     "terms":["understood the assignment","periodt"],"era":"2021"},
    {"sentence":"Ngl the tea was bussin and I was dead laughing.",
     "terms":["ngl","tea","bussin","dead"],"era":"2020"},
    {"sentence":"He's giving rizz and no cap he's also fire.",
     "terms":["rizz","no cap","fire"],"era":"2022"},
    {"sentence":"Bet I'm manifesting my glow up this era.",
     "terms":["bet","manifesting","glow up","era"],"era":"2022"},
    {"sentence":"She clapped back with receipts and it was lowkey savage.",
     "terms":["clapped back","receipts","lowkey","savage"],"era":"2019"},
    {"sentence":"The squad was hyped and the whole party was lit fr.",
     "terms":["squad","hyped","lit","fr"],"era":"2018"},
    {"sentence":"Big yikes, he was caught in 4K being salty.",
     "terms":["big yikes","caught in 4K","salty"],"era":"2020"},
    {"sentence":"She's in her villain era and it's giving main character energy.",
     "terms":["villain era","main character energy"],"era":"2022"},
    {"sentence":"That take is based and lowkey fire ngl.",
     "terms":["based","lowkey","fire","ngl"],"era":"2021"},
    {"sentence":"Highkey the vibe was bussin and I'm not even cap.",
     "terms":["highkey","bussin","cap"],"era":"2021"},
    {"sentence":"She was serving looks and the drip was immaculate, no cap.",
     "terms":["serving","drip","no cap"],"era":"2022"},
    {"sentence":"He popped off this season, no cap, W after W.",
     "terms":["popped off","no cap","W"],"era":"2022"},
    {"sentence":"The stans were hyped and the whole event was fire.",
     "terms":["stans","hyped","fire"],"era":"2020"},
    {"sentence":"She's in her healing era and living her best life fr.",
     "terms":["healing era","living her best life","fr"],"era":"2022"},
    {"sentence":"Ngl that era is over and the new vibe is bussin.",
     "terms":["ngl","era","bussin"],"era":"2023"},
    {"sentence":"The ick hit and he lowkey caught feelings at the same time.",
     "terms":["ick","lowkey","caught feelings"],"era":"2022"},
    {"sentence":"Deadass that was a W and the whole squad was gassed.",
     "terms":["deadass","W","squad","gassed"],"era":"2021"},
    {"sentence":"She manifested the glow up and now everyone is simping.",
     "terms":["manifested","glow up","simping"],"era":"2021"},
    {"sentence":"No cap she has rizz and the vibe is immaculate.",
     "terms":["no cap","rizz","vibe"],"era":"2022"},
    {"sentence":"Fr that was mid and the crowd was not it.",
     "terms":["fr","mid","not it"],"era":"2021"},
    {"sentence":"He's lowkey shook by the tea and salty about it too.",
     "terms":["lowkey shook","tea","salty"],"era":"2020"},
    {"sentence":"She threw shade but stayed unbothered the whole time.",
     "terms":["threw shade","unbothered"],"era":"2019"},
    {"sentence":"That L was big yikes and he was pressed all day.",
     "terms":["L","big yikes","pressed"],"era":"2020"},
    {"sentence":"Bet the squad is manifesting Ws only this era.",
     "terms":["bet","squad","manifesting","era"],"era":"2022"},
    {"sentence":"She understood the vibe and slayed every moment.",
     "terms":["understood the vibe","slayed"],"era":"2021"},
    {"sentence":"Periodt that fit was fire and she was serving.",
     "terms":["periodt","fire","serving"],"era":"2021"},
    {"sentence":"He clout chased and got ratioed, big yikes.",
     "terms":["clout chased","ratioed","big yikes"],"era":"2021"},
    {"sentence":"Lowkey she's in her soft life era and it's giving peace.",
     "terms":["lowkey","soft life","era","giving"],"era":"2022"},
    {"sentence":"Ngl that was bussin and it slaps differently at night.",
     "terms":["ngl","bussin","slaps"],"era":"2021"},
    {"sentence":"He touched grass and came back with main character energy.",
     "terms":["touched grass","main character energy"],"era":"2022"},
    {"sentence":"She let him cook and the results were fire, no cap.",
     "terms":["let him cook","fire","no cap"],"era":"2022"},
    {"sentence":"Fr the whole situation was sus and she was pressed.",
     "terms":["fr","sus","pressed"],"era":"2021"},
    {"sentence":"That's lowkey fire and hitting different this era.",
     "terms":["lowkey fire","hitting different","era"],"era":"2022"},
    {"sentence":"Deadass she has rizz and is living her best life.",
     "terms":["deadass","rizz","living her best life"],"era":"2022"},
    {"sentence":"The stans sent it and the whole thing went viral, periodt.",
     "terms":["stans","sent it","periodt"],"era":"2021"},
    {"sentence":"She caught feelings but stayed unbothered about the situationship.",
     "terms":["caught feelings","unbothered","situationship"],"era":"2022"},
    {"sentence":"Highkey the drip slaps and she understood the assignment.",
     "terms":["highkey","drip","slaps","understood the assignment"],"era":"2022"},
]

print(f"✅ Generated {len(MULTI_SLANG)} multi-slang sentences")

# ══════════════════════════════════════════════════════════
#  WRITE ALL FILES
# ══════════════════════════════════════════════════════════

# 1. Full Slang Lexicon
with open("slang_lexicon_full.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["term","normalized","category","sentiment_polarity","era","definition"])
    writer.writeheader()
    for s in SLANG:
        pol = 1 if s["category"] in ("positive_sentiment","praise","agreement","truth_assertion","encouragement","compliment") \
             else -1 if s["category"] in ("negative_sentiment","insult","dismissal") else 0
        writer.writerow({"term":s["term"],"normalized":s["normalized"],"category":s["category"],
                         "sentiment_polarity":pol,"era":s["era"],"definition":s["definition"]})
print("✅ Saved slang_lexicon_full.csv")

# 2. BIO Tagged Sentences
def bio_tag(sentence, term):
    tokens = sentence.lower().split()
    term_tokens = term.lower().split()
    tags = ["O"] * len(tokens)
    n = len(term_tokens)
    for i in range(len(tokens) - n + 1):
        if tokens[i:i+n] == term_tokens:
            tags[i] = "B-SLANG"
            for j in range(1, n):
                tags[i+j] = "I-SLANG"
    return list(zip(sentence.split(), tags))

def pos_heuristic(token):
    t = token.lower().strip(".,!?'\"")
    verbs = {"is","was","are","were","be","been","being","have","had","has","do","did","does",
             "go","went","gone","get","got","make","made","slayed","slays","bussin","giving","ate",
             "understood","ghosted","cancelled","clapped","simping","flexing","stanning","manifesting",
             "catching","popped","sent","ratioed","hyped"}
    dets  = {"the","a","an","this","that","these","those","his","her","my","your","our","their","its"}
    adjs  = {"lit","fire","salty","pressed","based","bussin","mid","sus","woke","delulu","lowkey",
             "highkey","gassed","shook","feral","extra","basic","unbothered","savage","thirsty"}
    conj  = {"and","but","or","so","yet","for","nor","because","although","while","since"}
    preps = {"in","on","at","by","for","with","about","from","to","of","into","onto","upon","after","before"}
    if t in verbs: return "VB"
    if t in dets:  return "DT"
    if t in adjs:  return "JJ"
    if t in conj:  return "CC"
    if t in preps: return "IN"
    if t.endswith("ing"): return "VBG"
    if t.endswith("ed"):  return "VBD"
    if t.endswith("ly"):  return "RB"
    if token[0].isupper(): return "NNP"
    return "NN"

bio_rows = []
bio_sid = 0
for s in SLANG:
    for ex in s["examples"]:
        for token, bio in bio_tag(ex, s["term"]):
            bio_rows.append({"sentence_id":bio_sid,"token":token,"pos_tag":pos_heuristic(token),
                             "bio_tag":bio,"slang_term":s["term"],"era":s["era"],"category":s["category"]})
        bio_sid += 1

# Also add multi-slang sentences
for ms in MULTI_SLANG:
    primary_term = ms["terms"][0]
    for token, bio in bio_tag(ms["sentence"], primary_term):
        bio_rows.append({"sentence_id":bio_sid,"token":token,"pos_tag":pos_heuristic(token),
                         "bio_tag":bio,"slang_term":primary_term,"era":ms["era"],"category":"multi_slang"})
    bio_sid += 1

with open("bio_tagged_sentences_full.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["sentence_id","token","pos_tag","bio_tag","slang_term","era","category"])
    writer.writeheader()
    writer.writerows(bio_rows)
print(f"✅ Saved bio_tagged_sentences_full.csv  ({bio_sid} sentences, {len(bio_rows)} tokens)")

# 3. Normalization Pairs
def norm_sentence(sent, term, normalized):
    pattern = re.compile(re.escape(term), re.IGNORECASE)
    return pattern.sub(normalized, sent)

norm_rows = []
for s in SLANG:
    for ex in s["examples"]:
        norm_rows.append({
            "slang_sentence": ex,
            "normalized_sentence": norm_sentence(ex, s["term"], s["normalized"]),
            "slang_term": s["term"],
            "normalized_form": s["normalized"],
            "category": s["category"],
            "era": s["era"],
        })
for row in augmented_rows:
    if row["slang_term"]:
        norm_rows.append({
            "slang_sentence": row["sentence"],
            "normalized_sentence": norm_sentence(row["sentence"], row["slang_term"], row["normalized"]),
            "slang_term": row["slang_term"],
            "normalized_form": row["normalized"],
            "category": row["category"],
            "era": row["era"],
        })

with open("normalization_pairs_full.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["slang_sentence","normalized_sentence","slang_term","normalized_form","category","era"])
    writer.writeheader()
    writer.writerows(norm_rows)
print(f"✅ Saved normalization_pairs_full.csv  ({len(norm_rows)} pairs)")

# 4. Temporal Stream
sorted_slang = sorted(SLANG, key=lambda x: x["era"])
era_groups = defaultdict(list)
for s in sorted_slang:
    era_groups[s["era"]].append(s)

stream_records = []
batch_id = 0
for era in sorted(era_groups.keys()):
    group = era_groups[era]
    random.shuffle(group)
    for s in group:
        for ex in s["examples"]:
            stream_records.append({"batch_id":batch_id,"era":era,"sentence":ex,
                "slang_term":s["term"],"normalized":s["normalized"],
                "category":s["category"],"is_novel":True,"label":s["category"]})
    for row in augmented_rows:
        if any(s["term"] == row["slang_term"] for s in group):
            stream_records.append({"batch_id":batch_id,"era":era,"sentence":row["sentence"],
                "slang_term":row["slang_term"],"normalized":row["normalized"],
                "category":row["category"],"is_novel":True,"label":row["category"]})
    batch_id += 1

known = set()
for r in stream_records:
    if r["slang_term"] in known: r["is_novel"] = False
    else: known.add(r["slang_term"])

with open("continual_stream_full.jsonl","w",encoding="utf-8") as f:
    for r in stream_records:
        f.write(json.dumps(r)+"\n")
print(f"✅ Saved continual_stream_full.jsonl  ({len(stream_records)} records, {batch_id} temporal batches)")

# 5. Augmented Sentences CSV
with open("augmented_sentences.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["aug_id","sentence","slang_term","normalized","category","era","is_augmented"])
    writer.writeheader()
    writer.writerows(augmented_rows)
print(f"✅ Saved augmented_sentences.csv")

# 6. Negative Examples
with open("negative_examples.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["sentence_id","sentence","has_slang","slang_term","era","category"])
    writer.writeheader()
    writer.writerows(neg_rows)
print(f"✅ Saved negative_examples.csv")

# 7. Multi-slang Sentences
with open("multi_slang_sentences.csv","w",newline="",encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["sentence","terms","era"])
    writer.writeheader()
    for ms in MULTI_SLANG:
        writer.writerow({"sentence":ms["sentence"],"terms":"|".join(ms["terms"]),"era":ms["era"]})
print(f"✅ Saved multi_slang_sentences.csv")

# 8. Train / Val / Test Splits
all_sents = []
for s in SLANG:
    pol = 1 if s["category"] in ("positive_sentiment","praise","agreement","truth_assertion","encouragement","compliment") \
         else -1 if s["category"] in ("negative_sentiment","insult","dismissal") else 0
    for ex in s["examples"]:
        all_sents.append({"sentence":ex,"label":s["category"],"slang_term":s["term"],
                          "normalized":s["normalized"],"era":s["era"],"sentiment_polarity":pol,
                          "is_augmented":False,"has_slang":True})
for row in augmented_rows:
    all_sents.append({"sentence":row["sentence"],"label":row["category"],"slang_term":row["slang_term"],
                      "normalized":row["normalized"],"era":row["era"],"sentiment_polarity":0,
                      "is_augmented":True,"has_slang":True})
for r in neg_rows:
    all_sents.append({"sentence":r["sentence"],"label":"no_slang","slang_term":"",
                      "normalized":"","era":"N/A","sentiment_polarity":0,
                      "is_augmented":False,"has_slang":False})
for ms in MULTI_SLANG:
    all_sents.append({"sentence":ms["sentence"],"label":"multi_slang","slang_term":"|".join(ms["terms"]),
                      "normalized":"","era":ms["era"],"sentiment_polarity":0,
                      "is_augmented":False,"has_slang":True})

random.shuffle(all_sents)
n = len(all_sents)
te, ve = int(0.70*n), int(0.85*n)
splits = {"train_full":all_sents[:te],"val_full":all_sents[te:ve],"test_full":all_sents[ve:]}
for name, data in splits.items():
    with open(f"dataset_splits/{name}.json","w",encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
print(f"✅ Saved dataset_splits/ → train:{len(splits['train_full'])}  val:{len(splits['val_full'])}  test:{len(splits['test_full'])}")

# ══════════════════════════════════════════════════════════
#  STATS REPORT
# ══════════════════════════════════════════════════════════

stats = f"""
╔══════════════════════════════════════════════════════╗
║           ADAPTIVE NLP — DATASET STATS              ║
╠══════════════════════════════════════════════════════╣
║  Slang lexicon entries         : {len(SLANG):>7}              ║
║  Original example sentences    : {sum(len(s['examples']) for s in SLANG):>7}              ║
║  Augmented sentences           : {len(augmented_rows):>7}              ║
║  Multi-slang sentences         : {len(MULTI_SLANG):>7}              ║
║  Negative (non-slang) examples : {len(neg_rows):>7}              ║
╠══════════════════════════════════════════════════════╣
║  TOTAL labeled sentences       : {n:>7}              ║
║  BIO-tagged tokens             : {len(bio_rows):>7}              ║
║  Normalization pairs           : {len(norm_rows):>7}              ║
║  Temporal stream records       : {len(stream_records):>7}              ║
║  Temporal batches (eras)       : {batch_id:>7}              ║
╠══════════════════════════════════════════════════════╣
║  Train / Val / Test split                           ║
║    Train                       : {len(splits['train_full']):>7}              ║
║    Val                         : {len(splits['val_full']):>7}              ║
║    Test                        : {len(splits['test_full']):>7}              ║
╠══════════════════════════════════════════════════════╣
║  Slang categories              : {len(set(s['category'] for s in SLANG)):>7}              ║
║  Eras covered                  : {sorted(set(s['era'] for s in SLANG))[0]} – {sorted(set(s['era'] for s in SLANG))[-1]}      ║
╚══════════════════════════════════════════════════════╝

Files:
  slang_lexicon_full.csv
  bio_tagged_sentences_full.csv
  normalization_pairs_full.csv
  continual_stream_full.jsonl
  augmented_sentences.csv
  negative_examples.csv
  multi_slang_sentences.csv
  dataset_splits/train_full.json
  dataset_splits/val_full.json
  dataset_splits/test_full.json
"""
print(stats)
with open("dataset_stats.txt","w") as f:
    f.write(stats)
