"""Measured maps of the lakeside: rows of digits or letters, one for each patch or each dot.

Each map was read from the original. The meadow maps hold one digit for each patch of dots
and are smoothed between patches when the scene looks them up; the crown's light holds one
letter for each dot.
"""

from __future__ import annotations

import string

import numpy as np

# fmt: off
# when the shade leaves each 4x4 patch of the meadow (rows 121-164, columns 0-119) as the
# leaves fall: 0 = by 8.5 s, or never in shade ... 9 = at 13 s, the last to go
SHADE_ORDER = (
    "000000000000000000455543223300",
    "000000000000344457866654554323",
    "000000000004566777788777665333",
    "000000003456678888888887765402",
    "000000023345678888777776651000",
    "000000002346777887765555500000",
    "334300002456788887764331000000",
    "345520002356778776655210000000",
    "023540002344544666554420000000",
    "344000000000003345543333000000",
    "230000000000000135554334200000",
)
# how brightly the winter snow lies in each 5x5 patch of the meadow (rows 116-165, columns
# 0-134): 0 = in blue shadow ... 9 = white
DRIFT_LEVELS = (
    "666666555666655455445644555",
    "567766555566777777776665665",
    "777777777777777555677656646",
    "777777777777777777776446767",
    "777777766677777777776546777",
    "566654544456677654454445676",
    "555532222334466543222223456",
    "555432222334556543211111233",
    "555433222334555542111111233",
    "554433223334555531111111223",
)
# how much summer sun reaches each 2x2 patch of the meadow (rows 122-161, columns 0-135),
# from 0 = deep shade under the tree to 9 = full sun; where the caption hides the original,
# the shape of the sun is guessed
SUN_MAP = (
    "78889998999999999887787899986668887431000000000010013250000000000000",
    "58889999999998988666667765655556767442000000000121022120000000000000",
    "88899999999999979799988643343235555440000000000131002120000000000000",
    "98999999999989999998985320253133455311000000000100111002354323100457",
    "87999999999978899999965121333324524331000000001121313020054434500014",
    "96999999999888899796540101232332331410000000001222220000263344432000",
    "97999999999998788563210021313341262230002000000322210012664455643343",
    "97989999989988963341010001333331351341203000032412121314777778766578",
    "97889999989978643030100001111210132241103000001212110147889998967577",
    "78789999999988752101000013100200042222021100000101230379999999986556",
    "68899999999988874431000013423330133321031320000332465798899999875301",
    "78679989999986766430020002232321221332121120000241036997587677554303",
    "54324675699987434230211021331021344343213122211343335796536554454331",
    "01001123234432202110000110000000000100000000012455564697977534543214",
    "00130000011210001111111200000001010000221110010288665575977543535343",
    "00030001011111111101111100000002121101300000110186545566778754332342",
    "00010012344455443333322221111100000001221000000076744457777734254142",
    "10111245678888887766666655554431000010014100000065786777787533353341",
    "20121489999999999999999887887763111110002210110034578999877540134253",
    "00001589988999989999999999999995211010011001121004467999887410244346",
)
# when the snow settles on each 2x2 patch of the meadow (rows 116-161, columns 0-135): the
# moment the patch is half white, from 0 = first to 9 = last; the scene's SETTLE gives the
# seconds. Under the caption, where the original is hidden, the times are guessed.
SNOW_ARRIVES = (
    "43233343464442223231124344334666776777757553457744456444544432322121",
    "34434433444244233321132442454477777776656756566657554446455345323223",
    "33331445645523332122353434334566777655656776555545543333544443433121",
    "43222323434233132332331234445545666554565676544433311123434333322133",
    "22132244242212122432232234355555654554664566543333122223232334231232",
    "23123212331302121323233344355644441556665455543433311312343442333213",
    "33322114332202221323242344544433443566647456544332422222332232221231",
    "34323443332223011312122332233223334567767657666664344323432232212140",
    "34534332322231013221123232312213335467766666566666653424232223212120",
    "44533322222211012222122223222233333345655665564556553321431212212121",
    "55444331122121212221221122122243334334566666556555554444322111122102",
    "54555443223111211211322222222333334434555565656551545544321312111211",
    "76654434332112221112223312333343443434456667766653556544433321112212",
    "76665344353333221112222323344543454554446667887554566654345331121100",
    "66655555554333322212124224656566645555566767777665666555455453222122",
    "66766554445434424434445444676666666656566677777776766655555455534333",
    "77757555333544335353455344775566566656566667766677786765565565544354",
    "57777564652524433444334355566766566757656646456588887777777665334344",
    "76675566545343332333544556677665576766577667566677888997776654433444",
    "65577545544334323333453546456566766555655575667778887895665544443455",
    "67567465453433343333545655566556757567557666667798977776544545444325",
    "67675556454243343443453455456666676756676566777787776555545655444423",
    "56775655545343534525555364546676655455677677677677775444355566664344",
)
# ...and the moment it is half melted again in spring, from 0 = first to 9 = last; the
# scene's THAW gives the seconds
SNOW_MELTS = (
    "65456565675675457675557665333321310223325232323412334455433444666565",
    "56656764555467467666576664542122111222333233333333345554454357666657",
    "66664767756746666566645555654423222333333223444655467776654566676565",
    "56676566555666766666556655554344323345433333445666677765646555556577",
    "66766655656676776566667655544344444444334432455655767676564667575676",
    "66767776657687767566666655544354544332233433445455566565566665768647",
    "66666776566687777676766554344445443322222343445545466666666656667667",
    "55566666566677877676766556664655454222111232222224455566666666676778",
    "44455566676777886778776656665665553321122222222222235566766677777878",
    "45355567676777887667766666665655555543323223333232335667677788888878",
    "34445557787778798666666665766555553544322222433333445566677788898888",
    "35434556676777887778666666666555554544333323332334444455667778898787",
    "23335555667877788777765666555545445444432232233333444444565678788788",
    "22334555546666788876666565444344434324433332223433543344554568888888",
    "33234544445666678776765664233322333333443332222344643444554577887877",
    "43334555554455688776544544212121222232333443242536443344457888887666",
    "22314334333455567576545442440012012223233222311121213333434686766635",
    "13335354652436766655335354232212123314213201001001122122222366766644",
    "32242345555355654544655445443321133333244233122151111111123246676555",
    "32234335434346555544553545223223333121222132213321112211225456886654",
    "24223154354545566543645543333113315223213332211211112223445444786675",
    "33342234454354665654452444123323242412342232322122222333354454585676",
    "22342333435456756635544353323333222121343233131022324444444944586787",
)
# fmt: on


# fmt: off
# how much light each dot of the willow's crown catches (rows 0-47, all 135 columns), one
# base-36 letter a dot: 0 = deepest shade ... z = full sun. Read from the original's
# leaves in summer and early autumn; where the original shows sky or water there, the
# scene draws no leaf
CROWN_LIGHT = (
    "qlojgigghg98cba4a8fd23222322234b8bhlqrttuvvttttrmhlijmkmlklkijjidffh"
    "ffb99dghhfbadchifmnnrsppuvwyxzyzyzyzyzyzyyolnvxvwxxxxxwutuutqptsuvw",
    "mkikhbihgfga7795678833432242456788hjonsssuutstsrnlkklliklljkfgfecdgh"
    "ef9a8iijjagaa9ejhdlnosssmtvyvvxzzzzzzzyzyyfssruvvuuututsosssrpnstut",
    "ppoledcefbb989669a94362753245677689chnqsutttttrqnomnmkmkiijikf9c9be9"
    "8cjijiiiiihdhjljfdbjmknonqrquuvzyyxyxyxxurqnklpotqtstrnnnolmlmooqqr",
    "omljjb7aefa7696876854a4334465658779cjlpqststssssnommmmiigghi987dced7"
    "9ikiiihiggaghghikc8bhlkjkonssrstyrxqnvnkmiinifgmplpmmzejnh6lkf3vnpm",
    "ojhhhd9debegcd9dbe6643332334647bb669alnnpstttsrpponnmllmhigfc84efd8b"
    "bchjhdchhaijheghhd9dcghplopsruunpllkkkeefdjdj9aabigeeeckchb7eebajin",
    "h9fifdghgcc9a68d9bc53444648c8657579chinonpststrqolmmklljhhfdfaad87ec"
    "eehjeeedejfig8dhgbhieedefjdpsmsjhgfjicfmf9696659a9gddcgiihihiehifil",
    "cfggfgfijid8a66987645324668878b677a9cflnolnsttqrpnnjlmkjihea678ggc9g"
    "ebffcfebhihhbcgfgfbihhcc7gahleidddb9a998b493462887bba9aghihhffhdijj",
    "77a98cegehg75735676c8h9788556755689ahdginqmrstpprnnkllhf9h84476gffdf"
    "a9ccadg7adcg87d9abgiehg857577adaflgad757462234466887ce8egddfgehehje",
    "b7869ea9bgf93477388bhkdab8b96976489bjiikmnpsqsrrpmpmllib9caa378bf9gh"
    "dbehd9ghbhehd8975dc79gd83277388afja7c754334224677798babfafhfdbhgghe",
    "c7597bfdfcaa7579cdhbedgeakfb76c779ebggllmsstsrsssomljge8677g5787777a"
    "gijigc7heijidb57cbf9gh9a545684c757663b971162437466a78cdhf9ggg9ccdbf",
    "b9b79ea89e76589bijglpomhhkicb9bebbkjfinnrrrttttsqrphgdac94a68949588f"
    "efa9iha8bgefd9ca6fb86f862357996ab67637532234239956bbeddgeefcbdd79bc",
    "efed6987776758cfjljnpppnkhhhdffifikkhgflonsqsustssnnlica87557a7768cc"
    "df7gjgh9cjhggefc798676663347a75697854232112247785546aacafhdeec9aggj",
    "4768376677ea8bfkpnpoppoupmljighmgmopjjpnopopqqttrophdbg844573477877c"
    "gcbc9bggaefaac89584466da26b9e786562a4020202627ac47c97c88a9be89ebach",
    "5b7756aba8fbddhmossrsusutrsnmqrrklnjkiilmqnpsvsupspnec999869458bidci"
    "iiaaddljijegebfb787b94ab66688a97774732121457245566577658eeaeaejfdhh",
    "89cbcad98bbbdoqstkqurtttuvutrponplpkljgjkhrsrqrlololdc889adhb8b9mlie"
    "debeophqplpjhflofdda79575cfee3796422542222235364664343ab78b9bdkhg9c",
    "fjaijccjfccililmmprrvtzzzxzwvsurrqpomjjfoomlsnoprqonfcdgdgeb88ebhnpi"
    "jqggmnstsspoptinogeje986c767674465111311148466778543874489cgkmoni8l",
    "moimkelnikgkjgkolmpqtvyzyyyzvxusnooldlimnmojlmllpsokolab7c7768bbckjn"
    "pllmrtqvtuvsttorpilphibaa677315231212121204426662447576248bfopqqufd",
    "soilnjlpllkkooommmrttwvzzzzzzvxwusljgnlfinghgokmntpnfbgc6555669ehmmo"
    "kmkqrrtvvvsttuoqrmkokjecgec644665642442223699543465445247ddkouuu78d",
    "pspruqrsqnpmpjmlmmpruwwyyzyzywutusqkghflimghoprlrpnlgfbbf626767dlomp"
    "lsnqptuxuxutruptvrprojoihac97434544122214423845232235324blhouuuea8c",
    "sststtuwtrsnkhihnsvtvuvzzzzzzyxusvnpnjmnpifnjnmlnjnjhieca46d3369aflm"
    "rtprnurwxytssssqurstsnolfcaadeic974233237544294547467258dhiososd67d",
    "vzyuuwvuvvppmiilnouuuuwxyzyzyxyzuqrnkroheemjinknijlkh88a54b624886ggm"
    "pnoqlpuwvxtwtspqpsrrusmlifffjgkfa66752245221243277422379ejmpnsvp97b",
    "zzzzyxvuxtsnlojoppmotvzxzzzzzzzzxtrplpphffhiknrnhmgf9768679733586cgj"
    "hpnokpuwvuuwuuppsronspnmknjnkkfegd6746463211322356320149enospv8865c",
    "yzyzyzyzvttpnmlnkmmmrpuvxzyzyzyzyvvtutplkkhkprqjec97baf9aaca44b8f7aa"
    "gdfimppopsuposprtplmoopnknopnnlgjfb88674202157778963244amqnqoc9766a",
    "zzzzzzzzzyvzrqnkikjjnqtvyzzzzzzzzwxsrroplmpnmookfdd6677eehf744795877"
    "dafkimmossmmnrnqsqkkosrsrssfyplmihda889351353742467436cghnmshc9755c",
    "yzyzyzyzyzxwvpojllkkmpwwyzyzyzyzyxyvtpoprrpmnmepda7739cdaad9e664af88"
    "5bbhnoprqsmlnpqsqmplmputmepytrpkjkka433720202377334768bfjmqrqeb762b",
    "zzzzzzzzzzzzxvooohhipprzzzzzzzzzzzutpqsrtqrmnrmpkd9aabcb57677d998gf7"
    "7adgnrppsnilrsnonmmnnnrmyefyvqsvnkda7454311106331569aadekrsvtuca76a",
    "yzyzyzyzyzyzwtpmmklmqprtyzxzyzyzyzusrtrptqpnpqnoni9b8cf997478b667bca"
    "bddgjrmmtljkppnkppnqhovzpyxlynpnohf97332232023333667dfbfoqruvvrv985",
    "zzzzzzzzzzzyzzvqrmnorttwvyyzzzzzxwsrusstmkpppjgmlheba5455757776aaeeg"
    "nlkjnssqppkjnqnppspjewuqzvvhvqlqmmik67411211222497cb58ehmiouuvuv977",
    "yzyzyzyzyzyyyvusrsmutsuxvxxzyzyzusrprrpnhknmocehcc9b8659365agbfeejkk"
    "pjlnpsqrqrnmnorqrsuuvtuwuqpqookrommmfa732121223478763bbfmemsrttub87",
    "zzzzzzzzzzzyzzzzsosorrtsuzywxvuytutsiimjfbkmibdhjg776768979agosrpplq"
    "myypssottoooottsprssrtsqmjjjlgjghaea6584334668a74395549gieltuwsfc9a",
    "yzyzyzyzyzxwyztsrsunruqqtttzwqqqoknjkjdafbacbc59ee898gb889cehrutpsrk"
    "kikruqqnurtswvustttqrrokhefggkjdicb8987223222233a642574bdjhoustueqa",
    "zzzzzzzxvvzyzznpossnoqsnspromklolkfhjgc76879dc77efdeceeiahjmmrttvnok"
    "feefgwftttstuwvuuusqslhgecdefjjccic9c974334446365754378ajmlntwvxvd7",
    "yzyzyxvuuuronljoqsqrmoomqmlmifedckki883426dgbeg97b9ecdfejmilouvtrnrg"
    "ffhhffnwxvvwquuwttqqonkfbcbemjjiddcbeabb64422aaa343437emkouqovuwpb6",
    "zzzzyyutsrliiiiosmntnklkiifc9a7778ch654535ec9cf7589a9bfhllsqrwxrlkhj"
    "ijkkgihgxxxthivnuutspojgfegllhilkgggfeeb7765349e564668knmrupmwsb684",
    "yzyxysoplllfdfjhkinqlnpmhgb9795337aa8b7478gedgfb998ddegmmpuwvyxzyxyz"
    "yzyzyzjhjktsuuxwuvrqoppkgjilnmqrorrqnmmfbea779bcbda9efpsovvwupd8664",
    "zxxvusmnkgfdcdjnohjnljiea9fd5647977f954587c9giafcfeaab9elnstvzyzyyzz"
    "zzzzzzzzzwvwuinwvrponqemlnrttrsttssrnprrgfddgcfllcdekkrruxvyuqa7472",
    "wwuuprqlkmmhadigeihmkee957b87936a898b7889de8cebeffgcebcjnsuwwyyzyxyz"
    "yzyzyzyzyzuuuuunwqqkkvugbsvstuuwvturpptonpfgmkhkljnmqpuvuxyqpa82322",
    "xutprlnkjhlh8fabcbc9aad86466468feaecead87c79dihihhihljmnrstrxxxvuutv"
    "vxzzzzzwvttusssuvwufssdh8ecajpnnuvxtspsonnnsspststttptsjvyzr9853021",
    "xuroomlpqmgeabaaadieb9887a3678efcbdbfbdgdccdghhihgilkmmottuuxuuuuvut"
    "vwyzxywvuuustutrusttuscbeeb9qstutuuuuursrrusutututuxwvvwyrc98630212",
    "zrontljlmlfbcbdbdlhea75a88887afbf9efe9cig999hgfbdegmospquvvxvusssttt"
    "svvyxxxussssssrtsssqrrprsh79isrdgftuvwvutuxxvtxwywxzzrscaa554622141",
    "pokkkhjhphgidecdgcdcb9999g675aaebaab78b9aaa99addejqtuvwuvxrststutrts"
    "tsywwwxwtqtrrquvprpuprrrxtbaiopccbwgtyyuuuvvuwuyvutwjfb783412020222",
    "jhgfigklkjjmjikomiefkbcd99a798deeggf7a897bda9ahjmpsvxxxwuutussssssss"
    "stzxxxvwssssrroqooorrpssxsoqlmod9nsdguvvuwxyxzzzxwiihd7642010101314",
    "ffdefgghnoppprtronpjmogbbdadhddddeee99b99dd9aihlqtuwxwxuuutttstrrsrr"
    "tsvuxwuwtsqqrqpqpqqtpsqqusrrurbaa8nleiyxyxxyyzyyuqeiee6130202120412",
    "ecefgffiprtlputrsuurprrlhiefedffhbdd9dabcehfkpplrwyvvvtuvussssrssrrr"
    "svxvxxuwurrroqpmnqoqrqprzsprssabcb9idstvszyyzvutsphee71211010101130",
    "bbcdcdhkpqnpprutwwxstuppomnknmmlkjcdbilhghjkosuuwxxzttuuuutrtqrqpqqq"
    "puvruwuwurqqnpopppmoppoqxstrpp9aaabibdqljywxwtuspmffc42220202020212",
    "abccdmhkmonossstutttsssrsssrssrnlmhikmoqmosrstvwyzzyxxxutsssoqpqnqrr"
    "pusssuvutspqonnpnmnpnnrqssrqoim98lkqdfvvuttttqsrnnfcc42511010101010",
    "agdadfckpmnpuvtsvsuvuwvtuvtutuuutpmnqprsttuuuvxvxzuyxxwutstqroopoppq"
    "rurqquuuuurqnpnpnpnpnqqqxqqpnonn9nohfvvjqwtqprppnle4bc2221202020212",
    "ebabaacgjpnqstuuzvxvvxvvvututuuussstuutvtuxxzzzzzzzxtstssssqoqnqoqoq"
    "svprsuvuvutqnqnmnpnqnqppyrpqnpmm9molrgsjryxwopnpmle6c82513110101431",
)
# fmt: on


# fmt: off
# when each dot of the crown loses its leaf (rows 0-47, all 135 columns): letter k, read
# in base 62, says the leaf falls in the tenth of a second before LEAF_DROP + k / 10. Read
# from the original's frames, a tenth of a second apart, as the first in which each dot
# looks more like the bare tree than like a leaf
LEAVES_FALL = (
    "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",
    "mRmInbferHjmdee2zo5hjgJhyB80I0CjnllKMsqsSqtKTMCCvRMutCm7DTvwFuDmtPlF"
    "LTPgRgGhEHppZIJqdTZcn9nMVqTRAHtVZZILrtljd1komrhqKhYolfh36zmsIks6noa",
    "XVdBDqumYUEDnvuerz3BHXIh0e00DAJILGAwtkhgdMlkH7guFfoJYmdufBvD0WCEQxgF"
    "zuGOdiUyGswTcgHhDHISIANxnU0DrSVRA9pK7DwrjcikijlhYUJvmb9knbWjEPPomjh",
    "8CXMXefwgovezno92eBglIW91002BL38DlLpmgz2BnLuDuhBWYd5vcDESCoagwvNlUQk"
    "klxuloGyJGmxqjhGrgFJZLk3SsrHVTMkrAjpJcDNnnb1fbaijjhB0g3idCGxDsbjij0",
    "Vd07vMOffpsSHDn2EBMPsGNarf0oIv0B1jtIbsqF2ndBGgCnhfxzdSpnC1BwFjnxsjlx"
    "DSOjCMgyGUdGIeRMrmyHnInmONrUzSnAtKrhjrAQznvie0oecrvJf0k6wxlIf1a6hi5",
    "vf90fmClqezsnuOGdsbDzhAYborx0i0hxCp6Bo4cLu0FLotuKm0uTCYwFIgnvDO2Cwhq"
    "R6mbdBQTHyylrDuciWYXcWZvAmtdjNYUk9LAf0Lsktpreg5ch76Pb9mexqvwmjhhhg0",
    "0001e600bmI8rmronlbegwgqHDik0007cnHgLgE1sCYgYBSNCyeuHM7WEAEzBNyJcNER"
    "dyLaQIGywuZk4mWxIxyBywIigrtulrpqrkMdmgpktQtvik52m82Zb3jjcg8jmkjhh30",
    "00000000aD9siwdffaBoH0Cg8BN010000eBlqdLh4cvvYJwntHnim6ZuOZeqk5deAKhu"
    "lI8BgqCIuwhFnecryE0lwmtkmitu0rNtJgRDEQfcAcktp6tkpi0X5o5mRxf5fkjhhf0",
    "0000000000LLpjCmuCBvTDsQ454nb0000gxFzodcZrGpnyfowg0FWnoFzLCNGJKyrih3"
    "Ikyf2BCruisy9wcmskvaZmC4gjW0oCJquLZwenzqmVmGBjfkngkxnnfiSFzIwmjiggZ",
    "00000000000600hin9IPFMel59D070000fHo7ecPrfScWnpbEBggKqYKsQi4jjp5iC3s"
    "ospSJRTVKZygkclaCJuB6dPo0A879HH9MaywWgqWHyZEDjzonkgHgyauHhw7prokkh0",
    "000000000000t827UmmelMcsa0d0005009GaSvDurr2ypIZZtzKqk5PFUpZfDjgtpNCj"
    "f57rLlrajwkjrllEKckVu8i8Y00V0aqrmzTlvZHBxrBKTJhsqipBg4KihqC6fobqlje",
    "000000000c0j0g0HvvMMumzmlio000f0midPIPTlTAwW9BGoUYrxKKeSGDKAO37pyxJJ"
    "zIMY1pnNpDBlJEFtYG8ktkyxf1xDnouKcpXPnKehmwHFxqCpsDxflfjczjoyAhzElk8",
    "0000000000Q40aAuqqevFgAtBBndd050D09oqCSHlILcLCa6GQRHVOWAJGzTVE6aGFtJ"
    "lzBVhywDZjLIkssqTNF3DBAzefdQXFsPiwXMtdRhqDEyzVp6tvgkqkwm19EbwvlAmlh",
    "000000000s20007qCMyiTHOguwv5E89AjgMFU8urdWDnyBVMWMkpsbK4okrAECypowQH"
    "eg2wqflSorOOrqwzGuvxECrfSoEQTECuCIheNDmGYOAStxwbAKrAofmHfBhDDoDsole",
    "0000000020fI21c1JJqCuaytlixBqcr0s5mzsE3yikhufdsqpXSZUTWXYXYYXfUSVSXU"
    "TVT70SVmOOExFIABuaowUjjvFRfIRHu4ceNL5OYGNOzrMcEyw5qOGjtlFrtzaxUrq7e",
    "00000g4vRp4048iMpzI9xhrGHInBsRmL3wSHNveXHrSpYWZYWDEONN9cKoCgLnwx9808"
    "6E0000e8xmrmjNKLmTkJgY8pfEn1XSpwnySpidtSSBVComeg1sMzZlbmq7CuwKq7rh9",
    "00080HEOyZGHwf6popipjigHIziFqzAHsr6v9vWRrrSzHUUYSFvgntmtFttEnktEm300"
    "200002dGmmuovtohoO4MvKKpgpAxyLKrizV69OPQSsMHHCPO9CNEooqysxPRiGxQ5hg",
    "00KCFyRngEoR9xzHjdazLa6Rx7Ikj7qh3rwYSDUHJGvzDJJDMGEvAusbyHOSLGJHwp30"
    "0000000dd9hbox9xovWwFCTxFFDKWDPiqCUKNrXRurULzNDpNNrInpnrjdqogMbkjhg",
    "ENFNogyxGxcmvRbR6CIGzxFmr8z86RV8XDBIArTMILwLlbjzEGISQRFoPHLTTBVWhd00"
    "00000004ik36kFcooyxwgptuKLGRSLQEIMVKJLtPJWECqrorzEMFpqlDDnoNq5jiidd",
    "jzzczRgqiCPGKEPgy8nxh4yG6hrwSyBxxDHhsEFK9nAr9js7STFdtFvtIKVVYNIJMg00"
    "00000000MrnsCpj8kNmpiyNGgVhNZRNVLLVOIUsLITINMvjAquprkldkPOeEgbig855",
    "iLMyQAzqgBxx6ao8mrAlqEUVXWWHxHmABvEreGJnsOQyRkzFQzEEMIebTLIWNREx3300"
    "00m00063WoOEIPK9aq9uQpSimpufyEPXNLVZMjsWWXTSKOgmfoFcsyprwuD63jgg800",
    "PRuDIqXxqpEcyOxMGiOaYDNGXKIx7omlAPmyEMzFisGXCEEXzwDGIMOxVKHCMIEJJLqE"
    "0000000JmKuIIIMQqrkq8gmfjeprrjTDONVSvmONNTMMNJMJFWwKGE0nGnP4hh6g100",
    "GncIpaQmSAhUoEPdiBNWDLOJNSDZwLHiIk9INGlOIAFCHGZxQNBKPKiLTJLLzKLJKPMG"
    "e070vaJpKBMIMLLJwrCiP9pmd7tGtzw7ZIVWZSXNNXPNNNMSNOLyDnnag0ninhe2000",
    "qqCyhjbaFLGMYAFTHkrQHRQQNOwcacxpj8MGyMUJFFFmEXREDyFDHYPTYKyJAJILJKtK"
    "hl00zHHJiKjKKIIKzLCNQQNL03oEDh0tyJVkCKzPPYFQOMONDNeg9p0jhhhhh600000",
    "zMB63jhgNmkwPVRkgCEAuSKIjPDcbPmlikIWNyCF4zJyNUQHHIzJMXXVZzvLLJLKKJMK"
    "KtlGHHLDKJLKLKOpAEKqRLMzeK8DBo0rzFbpIzeHOYHPMLNyQHlrkiihigh20000000",
    "H9hjhqrAVMIUzKbkULTIWRuqNnmxUqSFwRGGHVECwCRCueFHYRKKMWQWZPLLILLKjLgK"
    "Jq1vbKMHGKKLyLtNKMLOLMBH0KMUbj7uxcimZTrMKWwNPHSPBiuk0gid66000000000",
    "9AhqtOOJUuFzJqHsxp9zxGFFEEmDzUwwmyVtEulUJKSOcLYIKSOSLWyJLJLIKuLJLlLK"
    "KE0KxyIwHAMKLKLGKKDLOLLJjvKNS8rACG5hzDjIKGKOPAIONck000g400000000000",
    "xr7IOMUHFRCtlgFLOZRkILNHIGFDFGSIVCHVLZKPwMsgLJyHKUSKMUWKDJJLtKrKFKiK"
    "rvoE0BJJIIKMxLKMKLKMKKLL8JKJQ64g5snfGpwwIFvspNOOL009006300000000000",
    "FABZMEHLCcIDJNLzacRLNNJLNHMPJIHyHONMKHGKOvHJDEmLLVPLNSOFLJLKLLLKkLNK"
    "LxkzNDJDJILLKLLMOLKJOKMKMKLKLIn9CbpgPH7ovImizMOKN00000f000000000000",
    "FNOOzIKLNZxJMNJakRLMMKLPLLLMNLMKXrIJJJOKJKKMPHKVHGHAOVNZJLJJKKeLKKiJ"
    "JD0LcJ3JEtIMKLKKKLIMKLIK0LKKMeKEJR0hABjg6GzOOMMMJ000000000000000000",
    "IHIuyMGKVMIMPVfgMMLMMMNMLOLNUNLRvWIKKJLKMMNLPODJHJFxPSOJMJPLKKKLKKMK"
    "NplyKJKIGIILJKKLLLMKKKLLkJLJLIMJIGRhj0eygi5JZOMKM00e005000000000000",
    "HRZpHTHIvmrLOmATTOLOONNNMNMLOPPeHJJLLMOMNOMOzztJvIvGQOMOJKKMzLJKvLIG"
    "kvjwmm0J7xCIKLLLKLKLKKKJFIJLJLIHIOMb0Fhzlldd8ZMNM00d000000000000000",
)
# fmt: on


# fmt: off
# when each dot of the crown grows its leaf back in spring (rows 0-47, all 135 columns):
# letter k says the leaf comes in the tenth of a second before LEAF_RETURN + k / 10. Read
# from the original as the first frame from which each dot looks more like a leaf than
# like the bare tree to the end of the year
LEAVES_RETURN = (
    "jc9eg4376b9dbie99bb3b6798aej26683d4gd4g963de8a9g9736f88ae769afc2476d"
    "d8g894e74c7ccge8c659ede9f65ebhdahjjjjjjjj89ba9fca712685c7d9g4ed7cff",
    "97d9dcfe89eb3b63b8dfh341188a6fa7afe47881164a36883a519a9c62b5793d7195"
    "3e6g6b11977767c77eeea5a9dc7j5d4a7jajjjjj1begb759ec78gc3a213a1g72f72",
    "6hbgic6he72af6d885889b913ea4631567fbada5a78c696a34697a89c753815a7b87"
    "a48931113991349dd997h88baie6877ajjjjjjjjgfh8dd9844eda9gc8e2c747c5da",
    "i76a8j5d7963a9889999a72131a9dba7bbac7a7539gcb18111b841449af9373213c3"
    "2f77a8de631efaj615b95eh37e894c4hj6e87b6777bi8gcgh75ec1fagjb95e918f7",
    "46c5551919acga5ceai98ab142a77gahd8ed8gc7eec77b41b9951ca6fa7813b31894"
    "cd81a59bbccd9cj1198999hd688h6997di8gh74141h8gb86i9911d2ea1c52fb6b52",
    "232dj195b1gacd5afdhgab55c7a3fa6566e54824gdd7i5d7893368cabhb513111111"
    "511141diad8gbdec11f2873a95bgd6h4hcf9deg9cbcbda6c4g7926e7de8g1bd16bc",
    "2cd8f5193d611da4b9hadcei479b7b2gjf82gb2h763b93if6abb5453a955a1712116"
    "614234648859f99f77a1368abbbdbie9aafbbb8h9ccbfgcfd9ef4351caie14aa94j",
    "e95bi7d337daga442b8c466bda7ced6eb37cc36ddeag7i8d979ebgb696a8e7gf4ag1"
    "2461171111e97debaigc12367b4a7e6f4g4365b4bg1ebd9475ch1daafebg1cac7da",
    "a7f45bbhc4774a7dd3467aa5bd4d8gaff2c599be3ejbb5788fe19ef67594i9g88cb6"
    "5e5cf4143j65gccbcca9a682a9aa598bdf43395eg9b7ejd6h28b837jaid94aaai88",
    "gd7gh4a6834597dafi75a1477ea7dafd7658gb3ja2de87ad58bb5179d8hde885ba2e"
    "dbb5d67b8e7c8dgb5f1bca4fad2fc92793c66fc615ec3ejd65b99cbcidc58cg48ab",
    "d8ad6h11ac8f8dj7799c88a79bf9bj6g6f74e63d723ce9afd4g8h5bhag5b8hfi884c"
    "32d88c94i74ae1f375d773c67afc7i779d5443i7b59c76igd9b66gceaaa1ccb1dg9",
    "7ieca8514addgh5hd6gg2g1a89cde3358937ifegeb667g99a976883b748866dc5d79"
    "bgge69b8f3bd92bb9117aca6776f9e44169118cj5128e8ac7b53cgbaahbe3d5145f",
    "baa6f287523h9b87gdb85gc9b92g6d533h5f834j946482cdb88eb764972d7615ia64"
    "g48416575a37h7d7e75g6d49848aa6ba9d45575d21ecbefdbh8a86bdi9gf6b971a8",
    "13g966e4h9b6fee9ag5ee69c3ij92giba18cfc7ebh3fb67bcgac948dfaa6d39c89f7"
    "da56bb8addgc5d247dc89a3d4f341e16bbecfcjag1b585ch98ee8jfagaah3g861i1",
    "63443d9897a965ec47c8h786ce9ae48675b7b8dcehb9d7ccfd5ffb9b64e1fdcfadb7"
    "8hg9fdj2gfb1b8d9b4fch9767jf64b32a7fgchjgdd873c6565a877gafac7ccfe2e1",
    "8d2d9fhdef8i92a5c948hcaf9jbj87d328g45ag67ajca9c6ebh775fe4d6f4b65c58d"
    "gdaf1hdf879fe176dic4b87cf691d1aa26gdbjjciffa773bd93abebccf8c6785cf2",
    "8ahbf777589e86f85feiehjejbj9f9997aghc858afhh8d1fca7ch44df6cc9cf478aa"
    "g6f8a2e2gd5h8dd96769bab856884jh5bc8c4jejchag512fd8d35daa7cace2eaf91",
    "a2c6cfcfb6dcfeji8bhe1f5d182i5g8iccc54aba3aa5eb76a34aa7ch7e997a7ca3c6"
    "523e3f8f99bc16abfa9fcgc12b8d86a8ce66b87bjada7j245e5e8d9abed66baecd1",
    "a2f86b9c1277c9aeb8ia9c6aj9jb8a565789adeef4cdbhh16fc42cfaeba7j1773df6"
    "8a64fg2a9eb4fj9f9365684bc2j7b38196f5i89bjd8cchj58d11ccaacf1e843ada1",
    "17141ffaebaf8ccgii8ehgbf1j1a38ji7g5bce8i7c5a8ad817fh9f7787cge994c23c"
    "gf9acj6c3bf9cda41h86b5d86ab6cc1db1eb5f765ag9ffcgic31ddbaf765b6hbdd1",
    "3ahc944fcaa257ci7853bg7fc6jj5cfgida7gaa6icf88e7cde58febc8i896dc9adc9"
    "825d74hc96fc6fab1gb8a6cb64a2cec891cedb838cabafdeaig59adac9c8dggifd1",
    "111b6c78af89ca45eafb8gc87ijj9ijj97bh8dhf5aj6dcaa5cj1e1a9a6ec974e7feb"
    "3hcff83368bfc53156abad932797996dd448ej5ad97ejbjefei4a89a7b98cgcbac1",
    "jjjjjjjh5a5dbcbbccffehfgb9jjjjjjgc6d5d7ia71e383478fa71hcd8788495d462"
    "f95g36799b9ch58763b9377c15551dcab14fcebda3a8bgceda837dgafegfg8aef81",
    "jjjjjjjj785aa9efeg8b5j7jia5jjjgi8f8dbi5eif98159ca6cdch8ajbebdf778afa"
    "c6g8eb76cae659f615j58c477431879c538773ef8fd19gjeeb16dfg536fhcb8bbj1",
    "jjjjjjjjj343577ca78928b3jjjcjjjjje968cfe1b73c8eb9ej6a5c886736559bdei"
    "5d8ei87d7ga559e94396aadhg1ba659aa137ec8bc1c35ahch6518beb526cbabdjj1",
    "jjjjjjjjjjj6171dcg6364ijjj9jjjjjjj89ffg3degf5bbd68ee2181a1dhddadd7ia"
    "bab865481989cg7g7a8ccfa7f11d19ci47b92eb2699acdb7c575e5b66e9hb98a9j1",
    "jjjjjjjjjjja5jab2ccgd4gcjjjjjjjjjj4g297ab5j9b993a85bdhbbd46e7cabb47d"
    "ehgb5fbgd79754155i2dheiga8fd5dgac19c91689b2c25e19257ci5ddb7hebihd7a",
    "jjjjjjjjjjja1jj6a944acahjjjjfjjgejf4632ce892e66c7aa955e887174i8baba5"
    "8641ice4b4545253a6531g97jib43ac1c494c5eec886bb7bbgc85baf8da96e8d9g1",
    "jjjjjjjjjj1djj49bcfa6h8ebafdj7fi8jgcb738c55f58gh61728478569aa7ed6696"
    "c872e98886188aa7582d6f99je5d23fc7865af3eb5b982bhaadfeb8cgg5f98eecgd",
    "jjjjjjjjjj9ajj1b749d264gjjchfjg8de463gabf17c88c994dbaf5gbdb81c9ddb66"
    "adbfceb7a91bb9a81753a8bi3a7348a935ef47c69984a99f85b9dae6a4d27b8c9c1",
    "jjjjjajjc9a6j1fh45b7af99de9adfbjbhc8a7i9ddeaefabbb3ad7aa14bad5de9eed"
    "fdg66fcb152af6d8a7845ddc63e639aj4585g4162fg54f799hb665ea4aa2g93caja",
    "jjjjjc5adb9a1ab4b84g9db666c8a3c5i93549f16bf6ab85deebee15c1851817agd5"
    "2326jc6712584375817365gbe7cj12d6193bdfa8b129ccedia484dd91f7a95bhda8",
    "jji7f76499669chbbddbdde668d5b886abh9g88d6726f9egaf69657669251616aigj"
    "jjjjjj4389a49379g2jf668be8b926cb396hg43312576745g74985e1a933f6hajcf",
    "jjd76b2cdcc3g986dfg85gh39g6ddhbei576811111abfdig1hbcgaaj7773a4179cjj"
    "jjjjjj2276f7a1d8bab562acci9a2cce17254b8e844c847a44a6b8g8bfbccdfaa5d",
    "9674hd9969fc93f3h86ddhjcgjgjghbaa76866c365a1cfd97d749ach9354c7dgghjj"
    "jjjjjj6327b691e5a229b3a8456322b71cae8dd9d5e7bbcb87hd3ff17cc4bjacd6j",
    "679gb4ebd836574jfjghgfjejjcce8jjje352h99hc8bgd9he9ic8fhh95859d57jjjj"
    "jjjjjjbjafd4c66a51959c427c8456f42e4da4b7a3c44ae8dad7cdfd34e7fh9ab5j",
    "5559388be85biigjiicfg8jjeigdfjjj8g9ef8bih539bjed9jgj9gjj8974adefjjjj"
    "jjjjjjjjifhjjjj745913d3gfda3626914c44db14423b4jcecchajbbba7ijchfh6j",
    "488777a7bbdfdcgcejbj96gi8hj7fjjjfadccd6ce9e8egjdcbfe2eji978hddjjjjjj"
    "jjjjjjjjjjjjjjj98886da26ji778cj63996fe75441777jbj185jjjcjcbibb8jgji",
    "7hf6bg8icajaid7igddh98jjfajjjjjjijjc8cf7j7dfeejhb8cjafjiac6dgjjjjjjj"
    "jjjjjjjjjjjjjjjjjjccf41e783512ba674e66a795389bjjjj69jjjjjjiij6jjjjj",
    "ic79gdifdjcegfbj99gbjjjjjjjjjjjjjjjjagjbjeb9gb9gca6j9aji9d9ijjjjjjjj"
    "jjjjjjjjjjjjjjjjjj549jfj1ia7b1g5672a511746246jjjjjjjjjjjjjjjjj9jjjj",
    "cadghfjhbjhgaf7ijbjjjjijjjjjjjjjjjjjjjjjjjjja69eb7fi89dc9fjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjijjejaja411i87hf2611796138jjjjjjjjjjjjjjjjjjjjjj",
    "5jjffhbe3ejjifgccijjdjijjjjjjjjjjjjejjjjjjjj8h9e92fdjjfcbfjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjj5g71286igd8517j61jjjjjjjjjjjjjjjjjjjjjjjj",
    "i8jji9jfh1cccadjjjgdjjjjjjjjjjjjjjjfjjjjjjjjjhjheaecjjejjjjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjjjjjc674geij15jj6jjjjjjjjjjjjjjjjjjjjjjjjj",
    "fjjjejje9cjgdjjjjjcdjjjjjjjjjjjjjjggjjjjjjjjjjjjf9jfjjfjcjjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjjjjj9183bggj15djjjjjjjjjjjjjjjjjjjjjjjjjjj",
    "jjjjjjjjjjccjjjjjfjjjjjjjjjjjjjjjhijjjjjjjjjjjjjj9jbjjjjijjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjjjjjjb75ijjjj8edjjjjjjjjjjjjjjjjjjjjjjjjjj",
    "jjjjjjjjjjdcjjjhdgjjjjjjjjjjjjjjjjijjjjjjjjjjjjjjjjbjjjjjjjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj68ijjjjeegjjjjjjjjjjjjjjjjjjjjjjjjjj",
    "jjjijjjjjfdjjjfdjjjjjjjjjjjjjjjjcejjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjbjjjjidejjgejjjjjjjjjjjjjjjjjjjjjjj",
    "jjjjjjjjigjjjjjjjjjjjjjjjjjjjjjjcjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj"
    "jjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjigjjjejgeejfcgjjjjjjjjjjjjjjjjjjjjjj",
)
# fmt: on


def digits(rows: tuple[str, ...]) -> np.ndarray:
    """A map's rows of digits as a float32 table, one value per patch."""
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("a map needs rows of equal length")
    if not all(row.isdigit() and row.isascii() for row in rows):
        raise ValueError("a map holds only the digits 0-9")
    return np.array([[int(c) for c in row] for row in rows], np.float32)


LETTERS = string.digits + string.ascii_lowercase + string.ascii_uppercase  # 0 to 61


def letters(rows: tuple[str, ...]) -> np.ndarray:
    """A map's rows of base-62 letters (0-9, then a-z, then A-Z) as a float32 table."""
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("a map needs rows of equal length")
    if not all(row.isascii() and row.isalnum() for row in rows):
        raise ValueError("a map holds only the letters 0-9, a-z and A-Z")
    return np.array([[LETTERS.index(c) for c in row] for row in rows], np.float32)
