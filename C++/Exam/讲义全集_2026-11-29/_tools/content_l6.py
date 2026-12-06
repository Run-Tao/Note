# -*- coding: utf-8 -*-
"""第 6 讲：模板、I/O、异常与 STL（教材第 13--16 章，CP-13..CP-16）。"""

LEC = {
    "no": "6",
    "prefix": "L6",
    "title": "第 6 讲 模板、I/O、异常与 STL（第 13--16 章）",
    "usage": (
        "这一讲收口四块「会认就够」的内容：模板、流与文件、异常、容器迭代器。"
        "按「例题全解」一节的顺序做，先遮住解答自己算；「限时自检」一节的 20 分钟不是模拟卷。"
        "第 11 / 16 章是否考仍【待确认】，本讲只给判据与读程序能力，不押分值。"
    ),
    "adverse": [
        "表 B 中 CP-13 模板 2/5 卷 2 题 3 分、CP-14 I/O 2/5 卷 3 题 4 分、CP-15 异常 1/5 卷 1 题 5 分；样本极小。",
        "第 16 章容器迭代器在表 B 中无独立编码；2024 春手划把第 16 章标题划掉，【待确认】本学期要求。",
        "异常示例把错误消息输出到 cout 以便脚本核对；实际工程中错误应走 cerr，正文已注明。",
        "本学期考纲、题型分值、考期【待确认】；做题回执仍为 0。"
    ],
    "map_intro": (
        "往届 5 套复核 PASS：5 套 / 87 题 / 500 分。模板 / I/O / 异常各在 1--2 卷出现，"
        "分值都在个位数；容器迭代器无独立编码。这些是「往届出现过」，"
        "【我的判断】按读程序能力准备即可，不押编程分值。"
    ),
    "map_rows": [
        ("T1", "template<class T>、Array<int,5>", "T 由实参推导；类模板必须显式给类型与常量", "examples"),
        ("I1", "ifstream / ofstream、>>、eof()", ">> 跳空白；打开文件后先判状态", "examples"),
        ("E1", "try / throw / catch(...)", "按类型匹配；catch(...) 放最后", "examples"),
        ("S1", "vector / sort / map、end()", "end() 是尾后位置，不指向元素", "examples"),
    ],
    "map_b": [
        ("CP-15 异常处理", "1/5", "5"),
        ("CP-13 模板 / 泛型", "2/5", "3"),
        ("CP-14 输入输出 / 文件流", "2/5", "4"),
        ("CP-16 容器迭代器（无编码）", "—", "—"),
    ],
    "speed": [
        ("usage", "模板、文件流、异常、容器", "怎么用"),
        ("map", "想知道往届哪几卷出现过", "考情地图"),
        ("method", "异常匹配或模板实例化拿不准", "术语与方法"),
        ("examples", "要全解、要抄代码框架", "例题全解"),
        ("quiz", "想闭卷测 20 分钟", "限时自检"),
        ("answers", "做完要对答案和错因", "答案详解"),
        ("errors", "反复在流状态或模板上栽跟头", "高频错误"),
        ("cheat", "考前 30 分钟只翻一页", "本讲速查卡"),
    ],
    "speed_dest": {
        "usage": "怎么用这一讲", "map": "考情地图", "method": "术语与方法框",
        "examples": "例题全解", "quiz": "限时自检", "answers": "答案详解与验收线",
        "errors": "高频错误清单", "cheat": "本讲速查卡",
    },
    "definitions": [
        ("模板实例化", "编译器根据实参类型（或显式指定的类型）把模板生成具体版本的过程，发生在编译期。",
         "模板是图纸，编译器按你要的型号现场造一个真版本。"),
        ("栈展开", "异常抛出后，从 try 块开始沿调用栈逐层寻找匹配 catch，途中已构造的局部对象按逆序析构。",
         "异常往上跑一路，路过的局部对象都会被自动收拾掉。"),
        ("尾后迭代器", "end() 返回的迭代器表示容器最后一个元素之后的位置，不指向任何元素，只能用作比较终点。",
         "end() 是队伍末尾的「到此为止」牌子，不是最后一个队员。"),
    ],
    "methods": [
        ("模板两类与定义位置", "函数模板：template<typename T> T maximum(const T& a, const T& b)，T 由实参推导。\n"
                                "类模板：template<class T, int N> class Array，使用时必须写 Array<int, 5>。\n"
                                "模板定义（含实现）放头文件；编译期实例化要看到完整定义。\n"
                                "typename 与 class 在模板参数列表中等价；N 是编译期常量。"),
        ("异常匹配三规则与容器选择", "按类型匹配第一个 catch；catch(...) 捕获所有，必须放最后；"
                                "用基类引用捕获派生异常可避免切片。\n"
                                "容器选择：vector 随机访问快；list 插入删除快；set 去重有序；map 键值对。\n"
                                "sort / find / reverse 在 <algorithm>，迭代器 begin()/end() 配对使用。"),
    ],
    "examples": [
        {
            "id": "L6E1", "title": "函数模板与类模板",
            "prompt": "用 maximum 分别求 int 与 double 最大值，用 Array<int,5> 存一个值并输出大小。",
            "idea": "函数模板的 T 由实参推导；类模板的参数必须显式给出，N 是编译期常量。",
            "code": r"""#include <iostream>
using namespace std;
template <typename T>
T maximum(const T& a, const T& b) { return a > b ? a : b; }
template <typename T, int N>
class Array {
    T data[N];
public:
    T& operator[](int i) { return data[i]; }
    int size() const { return N; }
};
int main() {
    Array<int, 5> a;
    a[0] = 42;
    cout << maximum(3, 7) << " " << maximum(1.5, 0.5) << " "
         << a[0] << " " << a.size() << '\n';
    return 0;
}
""",
            "analysis": "maximum(3,7) 推导 T=int 得 7；maximum(1.5,0.5) 推导 T=double 得 1.5；"
                        "Array<int,5> 显式给类型与常量，a[0]=42，size()=5。",
            "key": "T 由实参推导，类模板参数显式给；模板定义放头文件。",
        },
        {
            "id": "L6E2", "title": "文件流读写",
            "prompt": "用 ofstream 写入 100 与 hello，再用 ifstream 读回并输出，最后输出 eof()。",
            "idea": "ofstream 隐含 ios::out；ifstream 隐含 ios::in；>> 跳过空白，按类型提取。",
            "code": r"""#include <iostream>
#include <fstream>
#include <string>
using namespace std;
int main() {
    ofstream out("cpp_lec_io_test.txt");
    out << 100 << " hello";
    out.close();
    ifstream in("cpp_lec_io_test.txt");
    int n = 0;
    string s;
    in >> n >> s;
    cout << n << " " << s << " " << in.eof() << '\n';
    in.close();
    return 0;
}
""",
            "analysis": "写文件得到内容 `100 hello`；读回 n=100、s=hello；"
                        "字符串读到文件末尾，eofbit 置位，eof() 为真输出 1。"
                        "实际工程中错误应写 cerr，此处为脚本核对输出到 cout。",
            "key": "ofstream 隐含 out、ifstream 隐含 in；>> 跳空白；读到末尾后 eof() 才为真。",
        },
        {
            "id": "L6E3", "title": "异常：throw / catch 与栈展开",
            "prompt": "divide(10,0) 抛 runtime_error，用 const 引用捕获并输出 what()。",
            "idea": "throw 抛对象，catch 按类型匹配第一个；用 const 引用捕获避免切片；catch(...) 放最后。",
            "code": r"""#include <iostream>
#include <stdexcept>
using namespace std;
double divide(double a, double b) {
    if (b == 0) throw runtime_error("zero");
    return a / b;
}
int main() {
    try {
        cout << divide(10, 0);
    } catch (const runtime_error& e) {
        cout << "caught:" << e.what();
    } catch (...) {
        cout << "caught:unknown";
    }
    cout << '\n';
    return 0;
}
""",
            "analysis": "b=0 抛 runtime_error，第一个 catch 按类型匹配，输出 caught:zero；"
                        "抛异常后栈展开，try 块内已构造的局部对象会逆序析构。",
            "key": "按类型匹配第一个 catch；catch(...) 最后；用引用捕获防切片。",
        },
        {
            "id": "L6E4", "title": "vector / sort / map",
            "prompt": "把 {3,1,2} 升序后遍历输出，再用 map 存 A=90 并输出。",
            "idea": "sort 作用在 [begin,end)；end() 是尾后位置；map 用 [] 访问键对应值。",
            "code": r"""#include <iostream>
#include <vector>
#include <map>
#include <algorithm>
#include <string>
using namespace std;
int main() {
    vector<int> v{3, 1, 2};
    sort(v.begin(), v.end());
    for (int x : v) cout << x;
    cout << " ";
    map<string, int> score;
    score["A"] = 90;
    cout << score["A"] << '\n';
    return 0;
}
""",
            "analysis": "sort 后 v 是 1 2 3；范围 for 连续输出 123；map 的键 `A` 对应值 90。",
            "key": "end() 是尾后位置；范围 for 遍历元素；map[k] 访问键值。",
        },
    ],
    "quiz_note": (
        "闭卷 20 分钟，4 题 × 5 分。先默写模板实例化、异常匹配顺序、end() 语义，"
        "再动笔；卡壳处（即使最后做对）记入回执表。这是讲义内练手，不是模拟卷。"
    ),
    "quiz": [
        {
            "id": "L6Q1", "points": "5", "prompt": "类模板的非类型参数 N 输出什么？",
            "code": r"""#include <iostream>
using namespace std;
template <class T, int N>
int total() { return N; }
int main() {
    cout << total<int, 4>() << '\n';
    return 0;
}
""",
            "explanation": "N 是编译期常量模板参数，显式给 4，函数返回 4。运行中不能改 N。",
        },
        {
            "id": "L6Q2", "points": "5", "prompt": "字符串流二次提取失败后，x 与 fail() 是什么？",
            "code": r"""#include <iostream>
#include <sstream>
using namespace std;
int main() {
    istringstream in("5");
    int x = 0;
    in >> x;
    in >> x;
    cout << x << " " << in.fail() << '\n';
    return 0;
}
""",
            "explanation": "第一次提取 x=5；第二次流已在末尾，sentry 直接失败，x 保持原值 5，fail() 为真输出 1。"
                           "读循环常用 while (in >> x) 避免用 eof() 做前置判断。",
        },
        {
            "id": "L6Q3", "points": "5", "prompt": "catch(...) 放在最前面会捕获什么？",
            "code": r"""#include <iostream>
using namespace std;
int main() {
    try { throw 1; }
    catch (...) { cout << "any"; }
    cout << '\n';
    return 0;
}
""",
            "explanation": "catch(...) 捕获所有异常，int 异常也被它接住，输出 any。"
                           "若在它后面再写具体类型的 catch，那个分支永远执行不到，编译器会警告——"
                           "所以 catch(...) 必须放最后。",
        },
        {
            "id": "L6Q4", "points": "5", "prompt": "end() 是否等于 begin()，以及首元素值。",
            "code": r"""#include <iostream>
#include <vector>
using namespace std;
int main() {
    vector<int> v{1, 2};
    auto it = v.end();
    cout << (it == v.begin()) << " " << *(v.begin()) << '\n';
    return 0;
}
""",
            "explanation": "end() 是尾后位置，不等于 begin()，第一个判断为 0；"
                           "begin() 指向首元素 1，解引用输出 1。",
        },
    ],
    "errors": [
        "函数模板的参数 T 推导不出来时以为运行时能指定——模板是编译期机制。",
        "把模板实现放 .cpp 而调用在别的翻译单元，链接时报未定义。",
        "把非类型模板参数 N 当运行时变量用。",
        "以为 ofstream 需要显式写 ios::out，或把 ifstream 当成可写。",
        "用 while (!in.eof()) 读文件，最后一行重复处理；应写 while (in >> x)。",
        "把 >> 跳过空白的性质忘了，导致读整行时改用 >> 而不是 getline。",
        "catch(...) 放最前面，后面的具体 catch 永远不执行。",
        "按值捕获派生异常导致切片，应按 const 基类引用捕获。",
        "异常未捕获却以为会静默继续——实际调用 terminate。",
        "把 end() 当最后一个元素并解引用，未定义行为。",
        "以为 sort 排完容器长度变化——长度不变，只重排元素。",
    ],
    "cheatsheet": [
        ("函数模板", "T 由实参推导；定义放头文件。"),
        ("类模板", "Array<int,5> 显式给类型与编译期常量。"),
        ("typename / class", "模板参数列表中等价。"),
        ("文件流", "ofstream 隐含 out，ifstream 隐含 in；>> 跳空白。"),
        ("流状态", "读完用 good/fail 判断；读循环写 while (in >> x)。"),
        ("异常三规则", "按类型匹配第一个；catch(...) 最后；引用捕获防切片。"),
        ("栈展开", "抛异常后局部对象逆序析构。"),
        ("vector / list", "vector 随机访问快；list 插入删除快。"),
        ("set / map", "set 去重有序；map 用 m[k] 访问键值。"),
        ("end()", "尾后位置，不指向元素，只作比较终点。"),
    ],
    "global_cheat": [
        ("CP-13", "模板 / 泛型", "编译期实例化；函数模板推导 T，类模板显式给；定义放头文件。"),
        ("CP-14", "输入输出", ">> 跳空白；getline 读整行；eof() 判末尾；ofstream / ifstream 打开模式。"),
        ("CP-15", "异常", "按类型匹配第一个 catch；catch(...) 最后；栈展开局部对象析构。"),
        ("CP-16", "容器迭代器", "end() 是尾后；范围 for；sort / find / reverse 在 <algorithm>。"),
    ],
}
