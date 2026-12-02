"""Measured maps of the lakeside: rows of digits or letters, one for each patch or each dot.

Each map was read from the original. The meadow maps hold one digit for each patch of dots
and are smoothed between patches when the scene looks them up; the crown's light holds one
letter for each dot.
"""

from __future__ import annotations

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
    "rlojgigghg88cb9598fd14130413043b7bhlrrttvvwttttrmhlijmkmlklkijjidffh"
    "ffb98dghhfaadchifmnnssppvvxyyzzzzzzzzzzzzyolnvyvxxyxyxxutuutrptsuvx",
    "mkikhbihgfga87a4769842523151547798hjonrssuutstsrnlkklliklljkfgfecdgh"
    "efaa9iijjagab9ejhdlnosrsmtvyvvwzyzyzyzxzxyfssruvvuuututsosssqpnstut",
    "qpoledcefba979568a85260744054667588chnrsutttttsqnomnmkmkiijikf8c8be9"
    "7cjijiiiiihdhjljfdbjmknonqsquuwzzyyyyyyxurrnklqotqtstrnnnolmlmoorqs",
    "omljjb8aefb6797885945a524355656886acjlpqrtstssrsnommmmiigghia88dced7"
    "aikiiihiggbghghikc9bhlkjkonsrrstxrwqnvnkmiinifgmplpmmzejnh7lkf4vnpm",
    "ojhhhd8debegcd8dbe5634240425556ba6599lnnpstttsspqonnmllmhigfc83efd7b"
    "achjhdchhaijheghhd8dcghplopssuunqllkkkeefdjdj99abigeeeckchb7eeaajin",
    "h9fifdghgcc9b59dabc44353739c956666achinonprtstqqolmmklljhhfdfabd96ec"
    "eehjeeedejfig8dhgbhieedefjdprmrjhgfjicfmf9797569b9gddcgiihihiehifil",
    "cfggfgfijid8965977554415567868a66799cflnolnsttrrqnnjlmkjihea577ggc8g"
    "ebffcfebhihhacgfgfaihhcc6g9hleiddda99988a584361877bb999ghihhffhdijj",
    "87b99cegehg66644777c9ha79864766478aahdginqmrstppqnnkllhfah93567gffdf"
    "b9ccbdg7bdcg97d9bbgiehg867678adaflgad766553143557896ce9egddfgehehje",
    "b7768e99bgf92567287bhkdaa8b95966388bjiikmnqsrssrqmpmllib8c9a277bf9gh"
    "dbehd9ghahehd8874dc78gd82367287afj97c745243305576788aaaf9fhfdbhgghe",
    "c7698bfdfcba8489cdhbedgebkfb85c789ebggllmsrtsrsssomljge8778g6697868a"
    "gijigc8heijidb67cbf9ghaa636593c666754ba72071528375b79cdhf9ggg9ccdbf",
    "b9a78e988e66488bijglpomhhkica9beabkjfinnsrsttttsrrphgd9c85967939487f"
    "ef99ih98agefd9ca5fa85f761447895ab66627440325048946abeddgeefcadd78bc",
    "efed7997877668cfjljnpppnkhhhdffifikkhgflonrqsustssnnlica96648a8778cc"
    "df8gjgh9cjhggefc899585754257b765a7945141203157886455bacafhdeecaaggj",
    "3758275667ea7bfkqnpoqpouqmljighmgmopjjpnopoprqttsophdbg835472567776c"
    "gcbc8bgg9efa9c79483556da16b9e776460a31000106079c37c96c7899be79eb9ch",
    "6b8765bbb8fbddhmossrsusutrrnmqqrklnjkiilmqnpsvsupspneca9a879549bidci"
    "iibaddljijegebfb888ba3bb75789aa7875641212367336475668568eebebejfdhh",
    "79cbcad97babdorstkrustttvvutsponplpkljgjkhsssqslololdc788adhb8a9mlie"
    "debeophqqlqjhflofdda69474cfee46955034513130444555634349b68a9bdkhg9c",
    "fjbijccjfccililmmpqrvtzzzxzwvsurqqpomjjfoomlrnopqqonfcdgdgeb98ebhnpi"
    "jqggmnrtrspoptinogeje995c676775374202220239375869452975399cgkmoni8l",
    "moimkelnikgkjgkolmqqtvzzzyzzwxusnooldlimnmojlmllqsokol9b6c6758bbckjn"
    "pllmstrvtuwsttorqilphiba9667224322020202113506560537475338afoprqvfd",
    "roilnjlpllkkooommmqttwvzyzzzyvwwusljgnlfinghgokmntpnfbgc746475aehmmo"
    "kmkqqrtvvvsttuoqqmkokjecgec55375655153313279a452556354338ddkouuu88d",
    "psqruqssrnpmpjmlmmpruwxyzzzzzwvtvsrkghflimghopslspnlgfabf616666dlomp"
    "lsnqptuxvxvtsuqtwrqrojoihac96525453213023504754323044415blhouuue98c",
    "rststtuwtrrnkhihnsvtvuvzyzzzzywurvnpnjmnpifnjnmlnjnjhiecb37d4279bflm"
    "qtprnuqwwytsrssqurstrnolfcbadeica65142328453395456558168dhiososd76d",
    "wzzuuwwuwvqpmiilnouuuuxxzzzzzxzzvqsnkroheemjinknijlkh87a45a615785ggm"
    "pnoqlpvwwxtwtspqpssrusmlifffjgkf965743054302152367330469ejmpnswp87a",
    "zzzzxxvuwtrnlojoppmotvyxzzyzzzzzwtqplpphffhiknqnhmgfa77876a742687cgj"
    "hpnokpuwvuuwuupprronspnmknjnkkfegd7755554120413265411059enospv9874c",
    "zzzzzzzzwttpnmlnkmmmspvvyzzzzzzzzvwtvtqlkkhkprrjec87aaf99aca35b8f79a"
    "gdfimppopsuposprtplmoopnknopnnlgjfb87665010247677954153amqnqoc87569",
    "zzzzzzzzzyvzqqnkikjjnqtvxzzzzzzzzwwsqroplmpnmookfdd5778eehf753896887"
    "dafkimmossmmnrnqrqkkosqsqssfxplmihda98a260444751558345cghnmshca664c",
    "zzzzzzzzzzywwpojllkkmpxwzzzzzzzzzxzvtpopsrqmnmepda6729cd9ad9e6559f78"
    "4bahnoprrsmlnprsrmqlmputmepytrpkjkka342711000467243758afjmrrreb753a",
    "zzzzzzzzzzyzwvooohhippqzzzyzzzzzzzutpqsrtqqmnrmpkdaabbcb67778da99gf6"
    "8adgnrpprnilqsnonmmnnnqmxefyvqrvnkda8363402015422479badekrsvtuca85b",
    "zzzzzzzzzzzzxtqmmklmrpstzzyzzzzzzzusstsptqpnpqnoni8b7cf987377b566bca"
    "addgjrmmtljkqpnkppnqhowzqyylznpnohf96423140104242657dfbfoqsuwvsv884",
    "zzzzzzzzzzzyzzvqqmnoqttwvyxzzzzzwwsrusstmkpppjgmlhebb4546767877abeeg"
    "nlkjnsrqppkjnqnppspjewuqyvvhvqlqmmik775021203133a7cb68ehmiouuvuva78",
    "zzzzzzzzzzzyzvusssmutsvxwxyzzzzzusspsrpnhknmocehcc8b7649264agbfeejkk"
    "qjlnpsrrrrnmnosqssuuwtvwvqqqookrommmfa640202032568662bbfmemssttua86",
    "zzzzzzzzzzzyzzzzroroqrtsuzxwwvuytutsiimjfbkmibdhjg867678a7aagorrpplq"
    "myxprsottoooottsprssqtsqmjjjlgjghaea7493425578b752a463agieltuwrfc9b",
    "zzzzzzzzzzywzztsssunsurqtttzxqrqoknjkjdafb9cbc49ee797gb879cehrutqssk"
    "kikruqrnurtsxvustttqsrokhefggkjdica88863040313249633473bdjhovstueq9",
    "zzzzzzzxvvzyzznpossnoqrnrpqomklolkfhjgc77889dc87efdeceeibhjmmrttvnok"
    "feefgwftttstuwvuuurqrlhgecdefjjccic9c983425355456763479ajmlntwvxvd8",
    "zzzzzxwuuusonljorsrrmoomrmlmifedckki782516dgaeg96b8ecdfejmilouwtsnsg"
    "ffhhffnwyvwwruvwttrqonkfbcbemjjiddcbeabb55331a9a252527emkouqovuwpb5",
    "zzzzxyutrrliiiiormntnklkiifcaa8788ch745444ecacf668aaabfhllrqqwwrlkhj"
    "ijkkgihgwxwthivnuutspojgfegllhilkgggfeeb877443ae655578knmrupmwrb785",
    "zzzxzsoplllfdfjhkinqlnpmhgb96944279a7b6568gedgfb897ddegmmpuwwyyzzxzz"
    "zzzzzzjhjktsvuywvvsqoppkgjilnmrrorsqnmmfae9769bcad99efqsovwwvpd8563",
    "yxwvusmnkgfdcdjnohjnljieb9fd6557a78fa45497c9gibfcfeabbaelnstvzxzxyzz"
    "zzzzzzzzzwvwuinwvrponqemlnqttrsttssrnpqrgfddgcfllcdekkqruxvyuqb7563",
    "xwuuqrrlkmmh9digeihmkee947b869269888a7788de8ceaeffgcebcjnsuwxyzzzxzz"
    "zzzzzzzzzzvuvuunxqrkkvvgaswstuuwwtvrpptonpfgmkhkljnmrpvvuxzqqa73231",
    "wutpqlnkjhlh9fbbcbc9bad87375559feaecead88c89dihihhihljmnqstrwxwvuutv"
    "vxzzzzzwvttusssuvwufrsdh9ecajpnnuvwtrpronnnsspstrtttptsjvyzra862112",
    "yusoomlprmge9b9a9dieb9786a2668efcbdbfbdgdccdghhihgilkmmottvuyuvuvvvt"
    "wwzzyyxvvuvstutrvsttuscbeea9rstutuuuuusssrvsutvtutuxxvwwzrc97621120",
    "zrontljlmlfbcbdbdlheb66a98988afbf9efe9cig9a9hgfbdegmospquvvxvusssttt"
    "svvywxwussrsrsqtssrqqrprrh89isqdgftuvwvutuwxvtwwxwwzyrrcba645531232",
    "pokkkhjhphgidecdgcdcb9898g574a9eaa9b68b99a998addejrtvvxuwxsststutrts"
    "tszwxwywtqtrsqvvqrquprsrytbaiopccbxgtyzuuuwvvwuywutwjfb774321110031",
    "jhgfigklkjjmjikomiefkbcda9b7a8deeggf8a998bdaaahjmpsvwxwwuutussrsrsss"
    "stzxwxvwssrsqroqooorqprswsoqlmodanrdguvvuwwywzzzwwiihd8551100010405",
    "ffdefgghnoqpqrtronpjmogbbd9dhddddeee89b98dd99ihlrtvwywyuvutttstrsssr"
    "tswuywvwtsrqsqpqpqrtqsrqvssrurba98nleizxzxyyzzzyvqeiee5221000200321",
    "ecefgffiprtlputrruurprqlhiefedffhbddadbbcehfkpplqwxvvvtuvursrsqsrrqr"
    "rvwvwxuwurqroqpmnqoqqqprysprssbbcbaidstvrzxyzvutsphee72120100010220",
    "bbcdcdhkqqnpprutxwystuppomnknmmlkjcdbilhghjkosuuxxyzttuuuutrtqsqqqrq"
    "quwrvwvwvrrqnpopppmoppoqystrpp8a9aaibdrljyxxxtvspmffc51300000000020",
    "bbccdmhkmonorsstutttssrrsssrssqnlmhikmoqmorrrtvwxzyywxwutsrsoqpqnqqr"
    "pussruvutspqonnpnmnpnnqqssqqoim99lkqdfvvuttttqrrnnfcc33420100010100",
    "9gdadfckqmnpuvtswsuvvwwtuvtutuuutpmnrpssttuuvvyvyzvyyxxutstqsoopoppq"
    "susqruvuuusqnpnpnpnpnqrqyqrpnonn8nohfvwjrwtqprppnle5ac0302100000020",
    "ebbbbacgjpnqrtuuyvwvvxvvvututuuursstuutvtuwxyzyzzzzxtstsssrqoqnqoqoq"
    "rvprruvuvutqnqnmnpnqnqppxrpqnpmmamolqgsjqywwopnpmle5c83422201010522",
)
# fmt: on


# fmt: off
# when each dot of the crown loses its leaf (rows 0-47, all 135 columns), one base-36
# letter a dot: letter k falls in the k-th of 35 even steps across the scene's LEAF_DROP.
# Read from the original as the time each dot stops looking like a leaf
LEAVES_FALL = (
    "0wv84rsmmdh9d18hidesenmvwe80unnjsaq59q4xfqgalgh4xwqk6jjf8lxvf6durlma"
    "7k4qhuuwtglcd88fvoniid8g9oqhldgi0000000000xwcgggolekash3qaf5ag6mb67",
    "hlfuac88kh8dsdmteia73squvixwotulvsuulwt9qgltwwxjbi6fuvxwwubmusuuwwxv"
    "v8q7sdgfbwdkmmckfc88hpek8fmhqpki000000000093glqjdclm6dmglmafj3kr6kr",
    "m2tm1cm58muf6mamkwxmxvvmouvlrmjprmoof9etdkg4famehbb6mdmlqd9s9mjfjcdg"
    "il88ootgg878fiu5hhil2jkdg3cmkkm00000n000342i9agjqrc9hi9gm8bcfkmbpbf",
    "0nmsl5msmpuswxqpsqorrkpqpoppcplikihbfelns64aah0imedabrfkfa67cccjdg8c"
    "acoi5108gani6f08lvdhn83sm9khtcp30g0ji0jljx91l3c56mp8g08m0dhj9d00k7l",
    "ruv4npoccgjlvxecghlnrqrpuouogpmggipoodeg964edefh268fsbfia9cfccq8j6c9"
    "c879g7ced98aid0ij8jvii6bojk8miika3k62kqwqgap4ejm0ghuheca99fee5c4esp",
    "fjemfbqdi9sjpwacxokjlrqpckfmefnpom7oqiur6ado9ialjisrmjbfk3cckgkknef8"
    "llherq81ici3deabc915xxpfipec8l2p3c6i994gcmid9gncq4lleeeli8fdch85omc",
    "eeijbh6869mliafkeg3dac81qlxmkes406jv4eu3lmsemi28mideprosfiopmtmi8kk1"
    "sge8mckcjdpg6ej8mcakgipwvveai18ggg6ddej3hkld74c6ai89jk89dt0adifgfs0",
    "8ipe1lasrksq3frluwibqmmduwob79m9erldcroa98f8m3jiili8d6dminww9a47qg4h"
    "kgboadofdf7ljc8a993cgdc8blwwu9n7p4qsnperelm9jagrloc3hec97g8aabica9g",
    "go6qped2crslrwmaasqlwvwwumqaj4g67vcogid8s82eipuij79wi77mkmfq0l4djjen"
    "q9permr8e0ao8bcbe9bcemgdfjgkquxva4qstip8spdo809m2ujdfdaa92lhfijf1kj",
    "4ak53wvlomrpklaf61lpgvdll8fmaf6almpj5ds0fs99khfcnheepvki9m098ljo8gu9"
    "7ewp9opej8k2c93caaecage88dbd7ldlrscmm6cmns8ds80ammdhgdeh0adgedaef98",
    "svxsl3poqcksk90jmhhbxsqkid6ge0m5m6lq8msaktsh9icdar6j3od2w4oet371jkwv"
    "uvakjckq1mpf8ksgg48ae88acdd8h3fi8doofs1lqqiclm06aidk74c8ffffdcdde4i",
    "l59cglmuqfa942p1al55a4efjgca8stpjgsk27849enmn2gifjkoiitdkqkjmna7pgli"
    "d348mhfk7seaiugeeffgebbgdde9bcbffa98ddv0muuj7keclepuea7ab28cfadfin7",
    "efgntlilpus2idjl8bdjn5fgehv4maoss3p7jrq0gqnrjm7cgjj8dkmqiluuknwq0gmq"
    "4qjrvoolpfrm3k9j8ln4oabgjbdcgebdf9caddjsjp8bd87ae3lgide82c48fcaifd7",
    "ws4umn8q3gel688ie7o88vkcs08gt89ggwjg8bl8d7r6jrnec8gcgqia7ggkatgbdk8l"
    "9gpmeejfba4cp9iqlabwxfe9q7tef3dgc5e5ca2cbceqgob3ii89igc3ckb2h8hfd0i",
    "mtwukahkilfimp8bslclxpkmbijfarkmlndkdk9d73eja4ac7ap67eiemq8q69c6gadl"
    "j34i9a0u66dwejaiep6c3immk06fqqmg8if87878acxxsdnonofksba8j6dhcc8acab",
    "junei63987k1isfofxuiob892fh49ldssj6qnf5mlg2dfgco5e6klo79rav6sdmpcoja"
    "4bf6v3d8klg89qk891cqejlc6nitvwfrelc9da07670f9lte9gsfa84dc6eanjjo1d2",
    "sgue7kkkojj7hn7jo782v80f0f082lihkg53bjpjg632kcf6cglc3pra7ohcgc7qkkgf"
    "8l6kft9u8ds8oeeolmmidfekoowju02pvuppeba989448br6akar9489c7gccm8l8lf",
    "cscoc687enac7771jd29a8o9ik40o0kacbbpqfeftefpuqkkgsqgfkc3lughmglcfrbm"
    "pur8s8m9lnddxooe7ux6c4cqveusjnfvxxopefba70adce9ep9wdb8913jcfoaf3cd5",
    "wv7klegcwullcgg7ej1knwo90700ljoopmjhfa987qban38gm8dowc7g8kgl0vklsi8m"
    "jgmr79uimfhu68n9lnotojqicu0letvsj4dp3lhea69a9ab9wuogc64ac6valrrdca9",
    "4kwqw78h8dg7jcd417k8bov40001kp14lbpdc8j1kcpglg9kvw72g6lltkd58hgqbusa"
    "abigbdmiomciea9me8moxpa1tfenvuqaejado6lqcc608659aa9k08197kmilf6a9a0",
    "v703gqr88dftnlc1lkqrfmq5e80dog0k0afo6fem1c7km8kc98ij7tdck0khmacifabi"
    "ltrakq8imu7mo7sqecincoccrqeujtcjfpe9aejsjcg970d76ego80a3hibo8053992",
    "g8408ckbe7jfcgrm7f6lj9jw6dei0909ikd3kd26pg0mpdfgpc0gukwhmo8cglr1kh9e"
    "s3c67ksuniibelg69vww6vxgjcf7aqwua4pj80pfafde7826933r64c7ieghca99980",
    "000073006co4ecedcb678h8enl9a00036cn8p8l0fkw8wktqki7gnq3vljljkqio6qls"
    "7ip5somihgxa2cvioiikiho98efgbedeeaq7c8dafsfg9a21c41x61aa684acaa9910",
    "000000005l4f9h7885kdn0k84kq0000007kbe7p926ggwohcfnc9c3xgrx7ea277jp9g"
    "bo4k8ekogh9mc76eil0bhcfac9fg0eqfo8slls86j6afd3fad90w2d2csi828aa9980",
    "0000000000ppdakcgkkgulfs222c600008imjd76xemdci8dh80mvcdmjpkqmopie991"
    "oai81kkeg9fi4h6cfag5xck28av0dkoegpxh7cjecvcmka8ac8aicc89tmjohca988x",
    "0000000000030099c4ormq7b24l0300008nd376re8t6vcd6lk88pewpfs92aad29k1f"
    "dfdtosuvpxi8a6b5kogk37rd0j434nn4q5ihv8evnixllajdca8n8i5gn9h3dedaa90",
    "000000000000f413ucc7bq6f5070002004m5tglgee1idoxxfjpea2rmudx8la8fdqka"
    "823epbe5ahaaebblp6avg494w00v05eecjubgxnkiekpuo9fe9dk82p99ek38d6eba7",
    "00000000060a080nggqqgcjcb9d00080c97rorubujhv4kmduweipp7tmlpjr13diioo"
    "joqw0dcqdlkbolmfwm4afaii80ilcdgp6dwrcp79chnmiekdfli8b8a6jadij9jlba4",
    "0000000000s205jgee7gm8jfkkc77020l04dektnbop6pk53mssnvrvjomjuvl35mmfo"
    "bjkv9ihlxapoaffeuqm1lkjj787swmfr9hwqf7s9ellijvd3fg8aeahc04l6hgbjcb9",
    "000000000f10003ekqi9unr8ghg2l44ja8qmu4ge7vlcikvqvqadf6p2daejlkiddhsn"
    "781he8btderreehjmggilke8tdlsulkgko97qlcmwrjtfih6jpejd8cn8k9lldlfdb7",
    "00000000108o1060ooekg5ifb9ike6e0f2cjfl1i9a9g87fedwtxuuvwwwwww8utvtwu"
    "uvu30tvcrrlimojkg5dhuaagms8osng267qp2rwmqrjeq6lih2ermafbmefj5iuee37",
    "0000082gsd20249qdjo4i9emnockfscp1htnqg7wnetdwvxwvllrqq46pdk8pchi4404"
    "3l000074icecaqppcuao8w4d8lc0wtdhcitd97fttkvkdc780fqjxb6ce3kghpe3e94",
    "00040nlrixmnh83ddd9da98noj9mejjnfe3g4gvseetjnuuwtmg8cfcfmfflcaflc100"
    "1000017mccgdgfd9dr2qgppd8djiippe9jv34rrstfqnnkrr4kqlddeifirs9mis298",
    "00pkmisc8lds4ijna75jp53si3oaa3e91ehwtlunomgjloolqmlgjgf6inrtpmonhd10"
    "000000077496di4idgvhmkuimmlpvlr9ekupqewsgeupjqldqqeocdcea7ed8q6aa98",
    "lqmqd8iimi6cgs6s3komjimce4j43sv4wlkojeuqophpb6ajlmotssmdrnpuukvv9700"
    "000000029a13am6ddiih8dfgppmstpsloqvpopfrovlkeedejlqmdebllcdqe2a9977",
    "ajj6js8e9krmplr8i4ci92im39ehtikiiln9flmp4cje4af3tum7fmgfopvvwqooq800"
    "00000000qecfkda4aqcd9iqm8v9qxsqvppvroufpouoqqgajegdeab7arr7l8698422",
    "9pqisjje8kii35d4cejbeluvwvvnincjkgle7mocfrsisajmsjllqo76upovqsli1100"
    "00c00031vdrlorp45e4gsdt9cdg8ilrwqpvxqafvvwutpr8c8dm6fidehgl31a88400",
    "rsgloewiedl6iriqm9r5wlqmwpoi3dcbjrcilqjm9fmwkllwjhlmoqrivpnkqoloopel"
    "0000000ocpgoooqseeae48c8a7deeaulrqvtgcrqquqqqoqomvhpml0cmcr29938000",
    "mc6od5sctj9udlr79kqvlproqtlxhpn9oa4oqmbrojmknmxisqkprp9puoppjppoprqm"
    "7030g5odpkqoqppohek9r4dc73fmfjh3xovvxtwqqwrqqqqtqrpilcc580c9c971000",
    "eeki9a65mpmqwjmunaesnsssqrh656ida4qmiquommmclwsllimlnwruwpiojoopopfp"
    "9b00jnno9pappoopjpkqssqp01dll90fiovakpjrrwmsrqrqlq784d0a99999300000",
    "jqk31a98qcahrvsa8kljgtpoarl66rcb9aovqikm2joiqusnnojoqwwvxjgppopppoqp"
    "pfbmnnplpopppprdjlpespqj7p4lkd0ejm6doj7nrwnrqpqisnbea99998910000000",
    "n49a9eejvqoujp6aupuovsgeqcciuetmhsmmnvlkhkskg7mnwsppqvsvxrppopppap8p"
    "oe0g6pqnmpppipfqpqprpqkn0pqu6a3gi69cxueqpvhqrntrk9ga089733000000000",
    "4j9efrrougmjoenfid4jimmmllcljuhhcivflgbuoptr6pwoptrtpviopopopgpopbpp"
    "pl0piiohnjqppppmpplprppoagpqt4ejkm29jlaopmprrjorq6a0008200000000000",
    "ie3orqunmskfb8mprxsaopqnommlmmtovknvpxprhqf8poinputpquvploopfpepmp9p"
    "egdl0koooopqippqpppqpppp4opos3282fc8mdhhomgfdqrrp004003100000000000",
    "mjkxqlnpk6oloqpj56spqqopqnqrooninrqqpnmprgnollcppvrpqtrmpoppppppapqp"
    "piajqloloopppppqrpporpqpqppppoc4k6d8rn3dgoc9jqrpq000008000000000000",
    "mqrrjoppqxioqqo5aspqqpprpppqqpqpweoooorpoppqrnpvnmnjrvqxopoopp7ppp9o"
    "ol0p6o1olfoqppppppoqppop0pppq7plos09jka83mjrrqqqo000000000000000000",
    "onogiqmpvqoqrv88qqpqqqqqprpquqpsgvoppoppqqqprrlonomirtroqorpppppppqp"
    "qdbipopomoopopppppqpppppaopopoqooms9a07i892oxrqpq007002000000000000",
    "nsxdnunogceprcjuurprrqqqqqqprrr7nooppqrqqrqrjjfogogmsrqroppqjpopgpom"
    "agahcc0o3ikopppppppppppomoopoponorq60m9jbb774xqqq007000000000000000",
)
# fmt: on


def digits(rows: tuple[str, ...]) -> np.ndarray:
    """A map's rows of digits as a float32 table, one value per patch."""
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("a map needs rows of equal length")
    if not all(row.isdigit() and row.isascii() for row in rows):
        raise ValueError("a map holds only the digits 0-9")
    return np.array([[int(c) for c in row] for row in rows], np.float32)


def letters(rows: tuple[str, ...]) -> np.ndarray:
    """A map's rows of base-36 letters (0-9, then a-z) as a float32 table of 0 to 35."""
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("a map needs rows of equal length")
    if not all(row.isascii() and row.isalnum() and row == row.lower() for row in rows):
        raise ValueError("a map holds only the letters 0-9 and a-z")
    return np.array([[int(c, 36) for c in row] for row in rows], np.float32)
