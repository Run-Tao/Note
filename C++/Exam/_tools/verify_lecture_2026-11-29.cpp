// 讲义整理版（2026-11-29）例题与限时自检的代码输出复核
// 编译：g++ -std=c++17 -Wall -Wextra -O2 verify_lecture_2026-11-29.cpp -o verify_lecture
#include <iostream>
#include <stdexcept>
#include <string>
using namespace std;

// ---------- 例题 1：构造 / 拷贝 / 析构 / static ----------
namespace ex1 {
class Box {
    static int alive;
    int id;
public:
    Box(int i) : id(i) { ++alive; cout << "C" << id; }
    Box(const Box& o) : id(o.id) { ++alive; cout << "P" << id; }
    ~Box() { --alive; cout << "D" << id; }
    static int count() { return alive; }
};
int Box::alive = 0;
void f(Box b) { (void)b; cout << "-f-"; }
void run() {
    Box a(1);
    { Box b(2); f(b); }
    cout << "-" << Box::count();
}
}

// ---------- 例题 2：值 / 指针 / 引用 + 默认参数 ----------
namespace ex2 {
void change(int v, int* p, int& r, int d = 5) {
    v += d; *p += d; r += d;
    cout << v << "," << *p << "," << r << "\n";
}
void run() {
    int a = 1, b = 2;
    change(a, &b, a);
    cout << a << "," << b << "\n";
}
}

// ---------- 例题 3：二分找第一次出现 ----------
namespace ex3 {
int firstPos(const int a[], int n, int key) {
    int lo = 0, hi = n - 1, ans = -1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] >= key) {
            if (a[mid] == key) ans = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    return ans;
}
void run() {
    int a[] = {1, 2, 2, 2, 3, 4};
    cout << firstPos(a, 6, 2) << " " << firstPos(a, 6, 5) << "\n";
}
}

// ---------- 例题 4：const 指针与二级指针 ----------
namespace ex4 {
void run() {
    int x = 3, y = 9;
    const int* p = &x;   // 所指不可改，指向可改
    p = &y;              // 合法
    int* const q = &x;   // 指向不可改，所指可改
    *q = 4;              // 合法
    int* const* pp = &q; // q 是 int* const，取址类型是 int* const*
    cout << *p << " " << *q << " " << **pp << "\n";
}
}

// ---------- 例题 5：前缀 / 后缀 ++ 与 << ----------
namespace ex5 {
class Num {
    int v;
public:
    Num(int x) : v(x) {}
    Num& operator++() { ++v; return *this; }
    Num operator++(int) { Num t(*this); ++v; return t; }
    friend ostream& operator<<(ostream& os, const Num& n) { return os << n.v; }
};
void run() {
    Num a(5);
    cout << a++ << " " << a << " " << ++a << " " << a << "\n";
}
}

// ---------- 例题 6：异常与栈展开 ----------
namespace ex6 {
struct Trace {
    int id;
    Trace(int i) : id(i) { cout << "T" << id; }
    ~Trace() { cout << "D" << id; }
};
double divide(int a, int b) {
    Trace t(1);
    if (b == 0) throw runtime_error("zero");
    return double(a) / b;
}
void run() {
    try { cout << divide(6, 0); }
    catch (const exception& e) { cout << "!" << e.what(); }
    cout << "\n";
}
}

// ---------- 限时自检 T1 ----------
namespace t1 {
class N {
    static int c;
    int v;
public:
    N(int x) : v(x) { ++c; cout << "A" << v; }
    N(const N& o) : v(o.v) { ++c; cout << "B" << v; }
    ~N() { --c; cout << "X" << v; }
    static int get() { return c; }
};
int N::c = 0;
void h(N n) { (void)n; cout << "-"; }
void run() {
    N a(3);
    h(a);
    cout << N::get();
}
}

// ---------- 限时自检 T2 ----------
namespace t2 {
void f(int x, int& y, int* z) { x++; y++; (*z)++; cout << x << y << *z; }
void run() {
    int a = 1, b = 2, c = 3;
    f(a, b, &c);
    cout << a << b << c << "\n";
}
}

// ---------- 限时自检 T3 ----------
namespace t3 {
int lastPos(const int a[], int n, int key) {
    int lo = 0, hi = n - 1, ans = -1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] <= key) {
            if (a[mid] == key) ans = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return ans;
}
void run() {
    int a[] = {1, 2, 2, 2, 4};
    cout << lastPos(a, 5, 2) << " " << lastPos(a, 5, 3) << "\n";
}
}

// ---------- 限时自检 T5：++/后缀 ----------
namespace t5 {
class C {
    int n;
public:
    C(int x = 0) : n(x) {}
    C& operator++() { ++n; return *this; }
    C operator++(int) { C t(*this); ++n; return t; }
    int get() const { return n; }
};
void run() {
    C a(1), b(1);
    ++a;
    b++;
    cout << a.get() << " " << b.get() << "\n";
}
}

int main() {
    cout << "ex1: "; ex1::run(); cout << "\n";
    cout << "ex2: "; ex2::run();
    cout << "ex3: "; ex3::run();
    cout << "ex4: "; ex4::run();
    cout << "ex5: "; ex5::run();
    cout << "ex6: "; ex6::run();
    cout << "t1:  "; t1::run(); cout << "\n";
    cout << "t2:  "; t2::run();
    cout << "t3:  "; t3::run();
    cout << "t5:  "; t5::run();
    return 0;
}
