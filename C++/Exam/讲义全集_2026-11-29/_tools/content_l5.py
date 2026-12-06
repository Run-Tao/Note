# -*- coding: utf-8 -*-
"""第 5 讲：类、对象与多态（教材第 10--12 章，CP-10 / CP-11 / CP-12）。"""

LEC = {
    "no": "5",
    "prefix": "L5",
    "title": "第 5 讲 类、对象与多态（第 10--12 章）",
    "usage": (
        "这一讲是往届判定完整三卷的共同考点：类 / 构造析构 / const / static / 友元。"
        "按「例题全解」一节的顺序做，先遮住解答自己算；「限时自检」一节的 20 分钟不是模拟卷。"
        "读程序时先画出每个对象的生命周期，再数构造 / 拷贝 / 析构。"
    ),
    "adverse": [
        "CP-10 类 / 构造 3/5 卷 13 题 56 分，是判定完整三卷的共同考点；但样本跨卷类，不写必考。",
        "CP-11 运算符重载 2/5 卷 3 题 17 分；2024 春手划把第 11 章标题划掉，【待确认】本学期是否只考概念与读程序。",
        "CP-12 组合继承 / 多态 2/5 卷 2 题 3 分；样本极小，只保留判据。",
        "本学期考纲、题型分值、考期【待确认】；做题回执仍为 0。"
    ],
    "map_intro": (
        "往届 5 套复核 PASS：5 套 / 87 题 / 500 分。剔除兜底码后，"
        "CP-10 类 / 构造析构 / const / static / 友元在判定完整的 3 卷中 3/3 出现，"
        "CP-11 重载与 CP-12 多态各在 2 卷出现。这是往届描述，不是本学期承诺。"
    ),
    "map_rows": [
        ("C1", "读程序里出现对象、拷贝、析构", "数对象产生方式：A a / A b=a / f(a) / new A", "examples"),
        ("C2", "const / static / 友元混排", "const 对象只调 const 成员；static 类外初始化一次", "examples"),
        ("O1", "前缀 / 后缀 ++、<< 重载", "前缀返回 T&，后缀哑元 int 返回值", "examples"),
        ("V1", "基类指针指派生对象、virtual", "三条件齐了才动态绑定；析构看是否 virtual", "examples"),
    ],
    "map_b": [
        ("CP-10 类 / 构造析构 / const / static", "3/5", "56"),
        ("CP-11 运算符重载", "2/5", "17"),
        ("CP-12 组合继承 / 多态 / 抽象类", "2/5", "3"),
    ],
    "speed": [
        ("usage", "对象生命周期、构造 / 拷贝 / 析构", "怎么用"),
        ("map", "想知道往届哪几卷出现过", "考情地图"),
        ("method", "多态三条件拿不准", "术语与方法"),
        ("examples", "要全解、要抄代码框架", "例题全解"),
        ("quiz", "想闭卷测 20 分钟", "限时自检"),
        ("answers", "做完要对答案和错因", "答案详解"),
        ("errors", "反复在构造析构上栽跟头", "高频错误"),
        ("cheat", "考前 30 分钟只翻一页", "本讲速查卡"),
    ],
    "speed_dest": {
        "usage": "怎么用这一讲", "map": "考情地图", "method": "术语与方法框",
        "examples": "例题全解", "quiz": "限时自检", "answers": "答案详解与验收线",
        "errors": "高频错误清单", "cheat": "本讲速查卡",
    },
    "definitions": [
        ("拷贝构造", "形如 ClassName(const ClassName& other) 的构造函数，用已有对象初始化新对象；不自定义时编译器生成逐成员复制的浅拷贝。",
         "照着已有对象再复制一个；含指针时默认复制的是地址，不是内容。"),
        ("虚析构", "基类中声明为 virtual 的析构函数，保证通过基类指针 delete 派生类对象时，派生部分的析构也会执行。",
         "用基类指针删派生对象时，虚析构确保把整个对象拆干净。"),
        ("多态成立三条件", "① 有继承关系；② 派生类重写基类虚函数；③ 通过基类指针或引用调用。三者缺一即为静态绑定。",
         "有父子、有重写、用父指针指子对象，三样齐了才动态选函数。"),
    ],
    "methods": [
        ("构造 / 析构调用时机清单", "A a：调用普通构造。\n"
                               "A b(a) 或 A b=a：调用拷贝构造。\n"
                               "f(a) 按值传参：调用拷贝构造；按引用不调。\n"
                               "new A：调用构造，delete 时才析构。\n"
                               "局部对象逆序析构；static 成员全对象共享、类外初始化一次。"),
        ("Rule of Three 与多态三条件", "Rule of Three：类若自定义了析构、拷贝构造、拷贝赋值三者之一，通常三者都要自定义，"
                                  "否则含裸指针时会出现浅拷贝双重释放。\n"
                                  "多态三条件：继承 + 虚函数重写 + 基类指针或引用；写 override 让编译器帮查签名。"),
    ],
    "examples": [
        {
            "id": "L5E1", "title": "构造 / 拷贝 / 析构计数",
            "prompt": "全局计数 c：A a; { A b(a); f(b); } 其中 f 按值传参。输出块结束时还活着的对象数。",
            "idea": "a 构造 c=1；b 拷贝 c=2；f(b) 按值再拷贝 c=3，f 返回时该临时对象析构 c=2；"
                    "内层块结束 b 析构 c=1；此时输出。",
            "code": r"""#include <iostream>
using namespace std;
class A {
    static int c;
public:
    A() { ++c; }
    A(const A&) { ++c; }
    ~A() { --c; }
    static int n() { return c; }
};
int A::c = 0;
void f(A) {}
int main() {
    A a;
    { A b(a); f(b); }
    cout << A::n() << '\n';
    return 0;
}
""",
            "analysis": "输出时只剩 a 还活着，所以是 1。按值传参的 f(b) 会多一次拷贝构造与一次析构，"
                        "这是读程序题最常见的漏算点。",
            "key": "按值传参调拷贝构造；局部对象逆序析构；数完再对输出时刻。",
        },
        {
            "id": "L5E2", "title": "const / static / 友元",
            "prompt": "类 T 有 static 计数、const 成员 get 与友元 twice，输出 get、twice、count。",
            "idea": "static 成员属于类，所有对象共享，类外初始化一次；const 成员函数承诺不改对象；"
                    "友元不是成员函数，但能访问私有。",
            "code": r"""#include <iostream>
using namespace std;
class T {
    int v;
    static int s;
public:
    T(int x) : v(x) { ++s; }
    static int count() { return s; }
    int get() const { return v; }
    friend int twice(const T& t) { return 2 * t.v; }
};
int T::s = 0;
int main() {
    T a(3), b(4);
    cout << a.get() << " " << twice(b) << " " << T::count() << '\n';
    return 0;
}
""",
            "analysis": "a.get()=3；twice(b)=8；两个对象构造后 s=2。"
                        "注意 static 成员函数没有 this，不能访问非静态成员。",
            "key": "static 类外初始化一次；const 对象只能调 const 成员；友元不是成员。",
        },
        {
            "id": "L5E3", "title": "初始化列表按声明顺序",
            "prompt": "类 O 声明顺序是 b、a，初始化列表写 b(1), a(b+1)，输出 getA、getB。",
            "idea": "成员初始化顺序按声明顺序，不按初始化列表书写顺序。b 先初始化为 1，a 再用 b+1 得 2。",
            "code": r"""#include <iostream>
using namespace std;
class O {
    int b, a;
public:
    O() : b(1), a(b + 1) {}
    int getA() const { return a; }
    int getB() const { return b; }
};
int main() {
    O o;
    cout << o.getA() << " " << o.getB() << '\n';
    return 0;
}
""",
            "analysis": "声明顺序 b 在前，所以 b 先取 1，a 再取 b+1=2。"
                        "若把声明顺序写成 a、b，a 会先用一个尚未初始化的 b，结果未定义。",
            "key": "成员初始化顺序看声明，不看列表书写顺序；const / 引用成员必须用初始化列表。",
        },
        {
            "id": "L5E4", "title": "重载 ++ 与虚函数多态",
            "prompt": "Counter 的前缀 / 后缀 ++，Base 指针指向 Der 后调用 f。写出输出。",
            "idea": "前缀 ++ 返回 Counter&（先加后用）；后缀带哑元 int 返回旧值。基类引用 + 虚函数重写 = 动态绑定。",
            "code": r"""#include <iostream>
using namespace std;
struct Counter {
    int v;
    Counter(int x) : v(x) {}
    Counter& operator++() { ++v; return *this; }
    Counter operator++(int) { Counter t = *this; ++v; return t; }
};
struct Base {
    virtual int f() const { return 1; }
    virtual ~Base() {}
};
struct Der : Base {
    int f() const override { return 2; }
};
int main() {
    Counter c(5);
    cout << (++c).v << " " << (c++).v << " " << c.v << " ";
    Base* p = new Der;
    cout << p->f();
    delete p;
    cout << '\n';
    return 0;
}
""",
            "analysis": "++c 先加到 6 返回引用，输出 6；c++ 返回旧值 6 后 c 变 7；"
                        "p 是 Base* 指向 Der，虚函数动态绑定派生版本，输出 2。",
            "key": "前缀返回 T&、后缀返回值带哑元；多态三条件齐了才动态绑定。",
        },
    ],
    "quiz_note": (
        "闭卷 20 分钟，4 题 × 5 分。先默写构造 / 拷贝 / 析构调用时机和多态三条件，"
        "再动笔；卡壳处（即使最后做对）记入回执表。这是讲义内练手，不是模拟卷。"
    ),
    "quiz": [
        {
            "id": "L5Q1", "points": "5", "prompt": "const 对象调用 const 成员函数。",
            "code": r"""#include <iostream>
using namespace std;
class T {
    int v;
public:
    T(int x) : v(x) {}
    int get() const { return v; }
};
int main() {
    const T a(3);
    cout << a.get() << '\n';
    return 0;
}
""",
            "explanation": "const 对象只能调用 const 成员函数；get 声明了 const，合法，输出 3。",
        },
        {
            "id": "L5Q2", "points": "5", "prompt": "写出局部对象析构顺序。",
            "code": r"""#include <iostream>
using namespace std;
struct A { ~A() { cout << "A"; } };
struct B { ~B() { cout << "B"; } };
int main() {
    { A a; B b; }
    cout << '\n';
    return 0;
}
""",
            "explanation": "构造顺序 a 后 b，析构顺序相反：先 b 后 a，输出 BA。",
        },
        {
            "id": "L5Q3", "points": "5", "prompt": "友元函数访问私有成员。",
            "code": r"""#include <iostream>
using namespace std;
class X {
    int v;
public:
    X(int x) : v(x) {}
    friend int get(const X& x) { return x.v; }
};
int main() {
    X x(5);
    cout << get(x) << '\n';
    return 0;
}
""",
            "explanation": "友元函数不是成员函数，但被授权访问私有成员，输出 5。"
                           "友元关系不传递、不交换。",
        },
        {
            "id": "L5Q4", "points": "5", "prompt": "通过基类引用调用虚函数，再显式调用基类版本。",
            "code": r"""#include <iostream>
using namespace std;
struct B {
    virtual int f() const { return 1; }
    virtual ~B() {}
};
struct D : B {
    int f() const override { return 2; }
};
int main() {
    D d;
    B& r = d;
    cout << r.f() << " " << d.B::f() << '\n';
    return 0;
}
""",
            "explanation": "r 是基类引用指向派生对象，动态绑定调 D::f 返回 2；"
                           "d.B::f() 用作用域限定符强制调用基类版本返回 1。",
        },
    ],
    "errors": [
        "按值传参忘算拷贝构造与临时对象析构。",
        "把初始化列表顺序当成初始化顺序——真正顺序是成员声明顺序。",
        "含裸指针类不写拷贝构造 / 析构，浅拷贝导致双重释放。",
        "static 成员在类内初始化（除整型常量特例）或类外初始化时又写 static。",
        "在 static 成员函数里用 this——静态成员没有 this。",
        "const 对象调用非 const 成员函数，编译报错。",
        "把友元当成员函数，或以为友元关系会传递 / 交换。",
        "重载只靠返回值区分，或以为重载能改运算符优先级。",
        "以为对象调用虚函数也动态绑定——对象调用是静态绑定。",
        "基类析构不写 virtual，用基类指针 delete 派生对象时派生部分漏析构。",
    ],
    "cheatsheet": [
        ("对象产生", "A a 调构造；A b=a 调拷贝；f(a) 按值调拷贝；new A 调构造。"),
        ("析构", "局部对象逆序析构；new 的对象 delete 才析构。"),
        ("static 成员", "全对象共享，类外初始化一次，不再写 static。"),
        ("const 成员", "const 对象只能调 const 成员函数。"),
        ("友元", "不是成员，可访问私有；不传递、不交换。"),
        ("初始化列表", "顺序按声明；const / 引用成员必须用。"),
        ("Rule of Three", "析构 / 拷贝构造 / 拷贝赋值通常三者一起定义。"),
        ("重载", "不改优先级；前缀 ++ 返回 T&，后缀返回值带哑元 int。"),
        ("多态三条件", "继承 + 虚函数重写 + 基类指针或引用；写 override。"),
        ("虚析构", "基类析构应为 virtual，否则派生部分漏析构。"),
    ],
    "global_cheat": [
        ("CP-10", "类", "class 默认 private；初始化列表按声明顺序；const / static / 友元判据。"),
        ("CP-11", "运算符重载", "不改优先级；= [] () 仅成员；前缀返回 T&、后缀哑元 int。"),
        ("CP-12", "继承多态", "三条件齐才动态绑定；虚析构；构造先基类、析构反序。"),
    ],
}
