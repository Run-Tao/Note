// 自动生成：所有例题与自检代码的输出复核，禁止手填输出。
#include <iostream>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

namespace L1E1 {
void run() {
    int a = 7, b = 2;
    cout << a / b;
    cout << " " << a % b;
    cout << " " << a / double(b) << '\n';
}
}  // namespace L1E1

namespace L1E2 {
void run() {
    int i = 5;
    cout << i++;
    cout << " " << ++i;
    cout << " " << i << '\n';
}
}  // namespace L1E2

namespace L1E3 {
void run() {
    int x = 0;
    bool r = (x > 0) && (++x > 0);
    cout << r << " " << x;
    bool s = (x == 0) || (++x > 0);
    cout << " " << s << " " << x << '\n';
}
}  // namespace L1E3

namespace L1E4 {
void run() {
    int a = 1, b = 2, c = 3;
    int d = (a = b + c);
    cout << d << " " << a << " " << (a == b) << " " << (a != b) << '\n';
}
}  // namespace L1E4

namespace L1Q1 {
void run() {
    char c = 'a'; int n = 5; double d = 2.0;
    cout << sizeof(c) << " " << sizeof(n) << " " << sizeof(d) << '\n';
}
}  // namespace L1Q1

namespace L1Q2 {
void run() {
    int a = 5, b = 2;
    cout << a / b << " " << a % b << " " << a / (double)b << '\n';
}
}  // namespace L1Q2

namespace L1Q3 {
void run() {
    int k = 3;
    int p = k++;
    int q = ++k;
    cout << p << " " << q << " " << k << '\n';
}
}  // namespace L1Q3

namespace L1Q4 {
void run() {
    int x = 1, y = 1;
    bool r = (x == 1) || (y++ == 1);
    cout << r << " " << y << '\n';
}
}  // namespace L1Q4

namespace L2E1 {
void run() {
    int x = 2;
    switch (x) {
        case 1: cout << "A";
        case 2: cout << "B";
        case 3: cout << "C"; break;
        default: cout << "D";
    }
    cout << '\n';
}
}  // namespace L2E1

namespace L2E2 {
void run() {
    int s = 0;
    for (int i = 1; i <= 5; ++i) s += i;
    int t = 0;
    for (int i = 1; i < 5; ++i) t += i;
    cout << s << " " << t << '\n';
}
}  // namespace L2E2

namespace L2E3 {
void run() {
    int a[5] = {3, 5};
    cout << a[0] << " " << a[4] << " "
         << sizeof(a) << " " << sizeof(a) / sizeof(a[0]) << '\n';
}
}  // namespace L2E3

namespace L2E4 {
void run() {
    int a[] = {5, 2, 8, 1, 9};
    int n = 5;
    for (int i = 0; i < n - 1; ++i)
        for (int j = 0; j < n - 1 - i; ++j)
            if (a[j] > a[j + 1]) swap(a[j], a[j + 1]);
    int lo = 0, hi = n - 1, key = 5, pos = -1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] == key) { pos = mid; break; }
        if (a[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    cout << a[0] << " " << a[1] << " " << a[2] << " "
         << a[3] << " " << a[4] << " pos=" << pos << '\n';
}
}  // namespace L2E4

namespace L2Q1 {
void run() {
    int x = 4;
    switch (x) {
        case 1: cout << "A"; break;
        default: cout << "D";
        case 2: cout << "B";
    }
    cout << '\n';
}
}  // namespace L2Q1

namespace L2Q2 {
void run() {
    int i = 0, s = 0;
    do { s += i; ++i; } while (i < 3);
    cout << s << " " << i << '\n';
}
}  // namespace L2Q2

namespace L2Q3 {
void run() {
    char s[] = "abc";
    cout << sizeof(s) << " " << strlen(s) << '\n';
}
}  // namespace L2Q3

namespace L2Q4 {
void run() {
    int a[] = {1, 3, 5, 7};
    int lo = 0, hi = 3, key = 4;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (a[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    cout << lo << '\n';
}
}  // namespace L2Q4

namespace L3E1 {
void byVal(int a, int b) { int t = a; a = b; b = t; }
void byPtr(int* a, int* b) { int t = *a; *a = *b; *b = t; }
void byRef(int& a, int& b) { int t = a; a = b; b = t; }
void run() {
    int x = 1, y = 2;
    byVal(x, y);
    cout << x << y;
    byPtr(&x, &y);
    cout << " " << x << y;
    byRef(x, y);
    cout << " " << x << y << '\n';
}
}  // namespace L3E1

namespace L3E2 {
int f(int a, int b = 2) { return a + b; }
double f(double a, double b = 2.0) { return a + b; }
void run() {
    cout << f(3) << " " << f(3, 4) << " " << f(1.5) << '\n';
}
}  // namespace L3E2

namespace L3E3 {
int fact(int n) { return n <= 1 ? 1 : n * fact(n - 1); }
int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
void run() {
    cout << fact(5) << " " << fib(6) << '\n';
}
}  // namespace L3E3

namespace L3E4 {
void run() {
    int a = 10, b = 20;
    int* p = &a;
    *p = 30;
    p = &b;
    int arr[3] = {1, 2, 3};
    int* q = arr;
    const int* cp = &a;
    int* const pc = &a;
    int** pp = &p;
    cout << *p << " " << *(q + 2) << " " << **pp << " "
         << *cp << " " << *pc;
    int* h = new int(7);
    cout << " " << *h;
    delete h;
    h = nullptr;
    cout << '\n';
}
}  // namespace L3E4

namespace L3Q1 {
void f(int x) { x = 9; }
void run() {
    int a = 1;
    f(a);
    cout << a << '\n';
}
}  // namespace L3Q1

namespace L3Q2 {
void f(int& x) { x = 9; }
void run() {
    int a = 1;
    f(a);
    cout << a << '\n';
}
}  // namespace L3Q2

namespace L3Q3 {
bool f(int a[]) { return sizeof(a) == sizeof(int*); }
void run() {
    int arr[4] = {1, 2, 3, 4};
    cout << f(arr) << " " << sizeof(arr) / sizeof(arr[0]) << '\n';
}
}  // namespace L3Q3

namespace L3Q4 {
void run() {
    int a = 5;
    int* p = &a;
    int** pp = &p;
    **pp = 8;
    cout << a << " " << *p << " " << **pp << '\n';
}
}  // namespace L3Q4

namespace L4E1 {
struct S { int x; };
class C { public: int x; };
void run() {
    S s{3};
    S* p = &s;
    C c{4};
    cout << s.x << " " << p->x << " " << c.x << '\n';
}
}  // namespace L4E1

namespace L4E2 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
    Node head(0);
    Node* cur = &head;
    for (int v : {10, 20, 30}) {
        cur->next = new Node(v);
        cur = cur->next;
    }
    Node* p = head.next;
    while (p) {
        cout << p->data;
        p = p->next;
        if (p) cout << " ";
    }
    cout << '\n';
}
}  // namespace L4E2

namespace L4E3 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
    Node head(0);
    Node* cur = &head;
    for (int v : {10, 20, 30}) {
        cur->next = new Node(v);
        cur = cur->next;
    }
    Node* prev = &head;
    while (prev->next && prev->next->data != 20) prev = prev->next;
    if (prev->next) {
        Node* del = prev->next;
        prev->next = del->next;
        delete del;
    }
    Node* p = head.next;
    while (p) {
        cout << p->data;
        p = p->next;
        if (p) cout << " ";
    }
    cout << '\n';
}
}  // namespace L4E3

namespace L4E4 {
int g = 1;
static int s = 2;
void inc() { ++g; ++s; }
void run() {
    inc();
    cout << g << " " << s << '\n';
}
}  // namespace L4E4

namespace L4Q1 {
struct P { int x; };
void run() {
    P a{5};
    P* p = &a;
    cout << p->x << " " << (*p).x << '\n';
}
}  // namespace L4Q1

namespace L4Q2 {
struct Node {
    int data;
    Node* next;
    Node(int d) : data(d), next(nullptr) {}
};
void run() {
    Node head(0);
    for (int v : {1, 2}) {
        Node* s = new Node(v);
        s->next = head.next;
        head.next = s;
    }
    Node* p = head.next;
    while (p) {
        cout << p->data;
        p = p->next;
        if (p) cout << " ";
    }
    cout << '\n';
}
}  // namespace L4Q2

namespace L4Q3 {
void f() { static int n = 0; ++n; cout << n; }
void run() { f(); f(); cout << '\n'; }
}  // namespace L4Q3

namespace L4Q4 {
extern int g;
int g = 7;
void run() {
    cout << g << '\n';
}
}  // namespace L4Q4

namespace L5E1 {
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
void run() {
    A a;
    { A b(a); f(b); }
    cout << A::n() << '\n';
}
}  // namespace L5E1

namespace L5E2 {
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
void run() {
    T a(3), b(4);
    cout << a.get() << " " << twice(b) << " " << T::count() << '\n';
}
}  // namespace L5E2

namespace L5E3 {
class O {
    int b, a;
public:
    O() : b(1), a(b + 1) {}
    int getA() const { return a; }
    int getB() const { return b; }
};
void run() {
    O o;
    cout << o.getA() << " " << o.getB() << '\n';
}
}  // namespace L5E3

namespace L5E4 {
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
void run() {
    Counter c(5);
    cout << (++c).v << " " << (c++).v << " " << c.v << " ";
    Base* p = new Der;
    cout << p->f();
    delete p;
    cout << '\n';
}
}  // namespace L5E4

namespace L5Q1 {
class T {
    int v;
public:
    T(int x) : v(x) {}
    int get() const { return v; }
};
void run() {
    const T a(3);
    cout << a.get() << '\n';
}
}  // namespace L5Q1

namespace L5Q2 {
struct A { ~A() { cout << "A"; } };
struct B { ~B() { cout << "B"; } };
void run() {
    { A a; B b; }
    cout << '\n';
}
}  // namespace L5Q2

namespace L5Q3 {
class X {
    int v;
public:
    X(int x) : v(x) {}
    friend int get(const X& x) { return x.v; }
};
void run() {
    X x(5);
    cout << get(x) << '\n';
}
}  // namespace L5Q3

namespace L5Q4 {
struct B {
    virtual int f() const { return 1; }
    virtual ~B() {}
};
struct D : B {
    int f() const override { return 2; }
};
void run() {
    D d;
    B& r = d;
    cout << r.f() << " " << d.B::f() << '\n';
}
}  // namespace L5Q4

namespace L6E1 {
template <typename T>
T maximum(const T& a, const T& b) { return a > b ? a : b; }
template <typename T, int N>
class Array {
    T data[N];
public:
    T& operator[](int i) { return data[i]; }
    int size() const { return N; }
};
void run() {
    Array<int, 5> a;
    a[0] = 42;
    cout << maximum(3, 7) << " " << maximum(1.5, 0.5) << " "
         << a[0] << " " << a.size() << '\n';
}
}  // namespace L6E1

namespace L6E2 {
void run() {
    ofstream out("cpp_lec_io_test.txt");
    out << 100 << " hello";
    out.close();
    ifstream in("cpp_lec_io_test.txt");
    int n = 0;
    string s;
    in >> n >> s;
    cout << n << " " << s << " " << in.eof() << '\n';
    in.close();
}
}  // namespace L6E2

namespace L6E3 {
double divide(double a, double b) {
    if (b == 0) throw runtime_error("zero");
    return a / b;
}
void run() {
    try {
        cout << divide(10, 0);
    } catch (const runtime_error& e) {
        cout << "caught:" << e.what();
    } catch (...) {
        cout << "caught:unknown";
    }
    cout << '\n';
}
}  // namespace L6E3

namespace L6E4 {
void run() {
    vector<int> v{3, 1, 2};
    sort(v.begin(), v.end());
    for (int x : v) cout << x;
    cout << " ";
    map<string, int> score;
    score["A"] = 90;
    cout << score["A"] << '\n';
}
}  // namespace L6E4

namespace L6Q1 {
template <class T, int N>
int total() { return N; }
void run() {
    cout << total<int, 4>() << '\n';
}
}  // namespace L6Q1

namespace L6Q2 {
void run() {
    istringstream in("5");
    int x = 0;
    in >> x;
    in >> x;
    cout << x << " " << in.fail() << '\n';
}
}  // namespace L6Q2

namespace L6Q3 {
void run() {
    try { throw 1; }
    catch (...) { cout << "any"; }
    cout << '\n';
}
}  // namespace L6Q3

namespace L6Q4 {
void run() {
    vector<int> v{1, 2};
    auto it = v.end();
    cout << (it == v.begin()) << " " << *(v.begin()) << '\n';
}
}  // namespace L6Q4

int main() {
    cout << "L1E1|";
    L1E1::run();
    cout << "<END>\n";
    cout << "L1E2|";
    L1E2::run();
    cout << "<END>\n";
    cout << "L1E3|";
    L1E3::run();
    cout << "<END>\n";
    cout << "L1E4|";
    L1E4::run();
    cout << "<END>\n";
    cout << "L1Q1|";
    L1Q1::run();
    cout << "<END>\n";
    cout << "L1Q2|";
    L1Q2::run();
    cout << "<END>\n";
    cout << "L1Q3|";
    L1Q3::run();
    cout << "<END>\n";
    cout << "L1Q4|";
    L1Q4::run();
    cout << "<END>\n";
    cout << "L2E1|";
    L2E1::run();
    cout << "<END>\n";
    cout << "L2E2|";
    L2E2::run();
    cout << "<END>\n";
    cout << "L2E3|";
    L2E3::run();
    cout << "<END>\n";
    cout << "L2E4|";
    L2E4::run();
    cout << "<END>\n";
    cout << "L2Q1|";
    L2Q1::run();
    cout << "<END>\n";
    cout << "L2Q2|";
    L2Q2::run();
    cout << "<END>\n";
    cout << "L2Q3|";
    L2Q3::run();
    cout << "<END>\n";
    cout << "L2Q4|";
    L2Q4::run();
    cout << "<END>\n";
    cout << "L3E1|";
    L3E1::run();
    cout << "<END>\n";
    cout << "L3E2|";
    L3E2::run();
    cout << "<END>\n";
    cout << "L3E3|";
    L3E3::run();
    cout << "<END>\n";
    cout << "L3E4|";
    L3E4::run();
    cout << "<END>\n";
    cout << "L3Q1|";
    L3Q1::run();
    cout << "<END>\n";
    cout << "L3Q2|";
    L3Q2::run();
    cout << "<END>\n";
    cout << "L3Q3|";
    L3Q3::run();
    cout << "<END>\n";
    cout << "L3Q4|";
    L3Q4::run();
    cout << "<END>\n";
    cout << "L4E1|";
    L4E1::run();
    cout << "<END>\n";
    cout << "L4E2|";
    L4E2::run();
    cout << "<END>\n";
    cout << "L4E3|";
    L4E3::run();
    cout << "<END>\n";
    cout << "L4E4|";
    L4E4::run();
    cout << "<END>\n";
    cout << "L4Q1|";
    L4Q1::run();
    cout << "<END>\n";
    cout << "L4Q2|";
    L4Q2::run();
    cout << "<END>\n";
    cout << "L4Q3|";
    L4Q3::run();
    cout << "<END>\n";
    cout << "L4Q4|";
    L4Q4::run();
    cout << "<END>\n";
    cout << "L5E1|";
    L5E1::run();
    cout << "<END>\n";
    cout << "L5E2|";
    L5E2::run();
    cout << "<END>\n";
    cout << "L5E3|";
    L5E3::run();
    cout << "<END>\n";
    cout << "L5E4|";
    L5E4::run();
    cout << "<END>\n";
    cout << "L5Q1|";
    L5Q1::run();
    cout << "<END>\n";
    cout << "L5Q2|";
    L5Q2::run();
    cout << "<END>\n";
    cout << "L5Q3|";
    L5Q3::run();
    cout << "<END>\n";
    cout << "L5Q4|";
    L5Q4::run();
    cout << "<END>\n";
    cout << "L6E1|";
    L6E1::run();
    cout << "<END>\n";
    cout << "L6E2|";
    L6E2::run();
    cout << "<END>\n";
    cout << "L6E3|";
    L6E3::run();
    cout << "<END>\n";
    cout << "L6E4|";
    L6E4::run();
    cout << "<END>\n";
    cout << "L6Q1|";
    L6Q1::run();
    cout << "<END>\n";
    cout << "L6Q2|";
    L6Q2::run();
    cout << "<END>\n";
    cout << "L6Q3|";
    L6Q3::run();
    cout << "<END>\n";
    cout << "L6Q4|";
    L6Q4::run();
    cout << "<END>\n";
    return 0;
}
