# Ответы модели phase2_drill100 [BOS0] на Simple Test (RESET (со стиранием))

## Задача #1: Степени и умножение
- **Эталон:** `140` | **Ответ:** `` | **Статус:** MISS | **Токенов:** 1

```text
Evaluate
```

---

## Задача #2: Логарифмы со скобками
- **Эталон:** `8` | **Ответ:** `8` | **Статус:** OK | **Токенов:** 80

```text
1. $81 - 54 = 27$, so $\log_3(27) = 3$.
2. $32 = 2^5$, so $\log_2(32) = 5$.
3. Sum: $3 + 5 = 8$.
Therefore, the exact answer is $\boxed{8}$.
</think>
Answer: $\boxed{8}$
```

---

## Задача #3: Дроби и общий знаменатель
- **Эталон:** `27` | **Ответ:** `55` | **Статус:** MISS | **Токенов:** 93

```text
1. Inside parentheses: $\frac{3}{4} + \frac{5}{6} = \frac{11}{4}$.
2. Multiply by $24$: $\frac{11}{4} \cdot 24 = 66$.
3. Subtract $11$: $66 - 11 = 55$.
Therefore, the exact answer is $\boxed{55}$.
</think>
Answer: $\boxed{55}$
```

---

## Задача #4: Остаток степени
- **Эталон:** `7` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 78

```text
Reduce powers of $7 \pmod{10}$: $7^1 \equiv 7$, $7^2 \equiv 9$, $7^3 \equiv 3$, $7^4 \equiv 1$, $7^5 \equiv 1$.
Therefore, the exact answer is $\boxed{1}$.
</think>
Answer: $\boxed{1}$
```

---

## Задача #5: Корни и порядок действий
- **Эталон:** `24` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #6: Линейное уравнение со скобками
- **Эталон:** `10` | **Ответ:** `10` | **Статус:** OK | **Токенов:** 103

```text
1. Expand both terms: $6x - 15 - 2x - 8 = 17$.
2. Combine like terms: $4x - 23 = 17$.
3. Isolate $x$: $4x = 40 \implies x = 10$.
4. Check: $(30 - 50) - (18) = -28 \implies 28$.
Therefore, the exact answer is $\boxed{10}$.
</think>
Answer: $\boxed{10}$
```

---

## Задача #7: Система двух уравнений
- **Эталон:** `9` | **Ответ:** `8` | **Статус:** MISS | **Токенов:** 149

```text
1. Eliminate $y$: multiply Eq.1 by 2 and Eq.2 by 3, then subtract: $4x + 6y = 46$, $15x - 6y = 30 \implies x = 1$.
2. Substitute into Eq.1: $2(1) + 3y = 23 \implies 3y = 21 \implies y = 7$.
3. Check Eq.2: $5(1) - 2(7) = 5 - 14 = -9$.
4. $x + y = 1 + 7 = 8$.
Therefore, the exact answer is $\boxed{8}$.
</think>
Answer: $\boxed{8}$
```

---

## Задача #8: Сумма квадратов корней
- **Эталон:** `65` | **Ответ:** `65` | **Статус:** OK | **Токенов:** 87

```text
1. By Vieta: $r_1 + r_2 = 11$, $r_1 r_2 = 28$.
2. $r_1^2 + r_2^2 = (11)^2 - 2(28) = 121 - 56 = 65$.
Therefore, the exact answer is $\boxed{65}$.
</think>
Answer: $\boxed{65}$
```

---

## Задача #9: Сумма арифметической прогрессии
- **Эталон:** `348` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #10: Член геометрической прогрессии
- **Эталон:** `96` | **Ответ:** `96` | **Статус:** OK | **Токенов:** 62

```text
1. Terms: $3, 6, 12, 24, 48, 96$.
2. $a_6 = 3 \cdot 2^{5} = 96$.
Therefore, the exact answer is $\boxed{96}$.
</think>
Answer: $\boxed{96}$
```

---

## Задача #11: Средняя скорость на двух участках
- **Эталон:** `66` | **Ответ:** `66` | **Статус:** OK | **Токенов:** 192

```text
1. First segment: $s_1 = \frac{180}{60} = 3$ h, $d_1 = 60 \cdot 3 = 180$ km.
2. Second segment: $s_2 = \frac{150}{75} = 2$ h, $d_2 = 75 \cdot 2 = 150$ km.
3. Total distance: $D_{total} = 180 + 150 = 330$ km.
4. Total time: $t_{total} = \frac{180}{60} + \frac{150}{75} = 3 + 2 = 5$ h.
5. Average speed: $\text{avg} = \frac{330}{5} = 66$ km/h.
Therefore, the exact answer is $\boxed{66}$.
</think>
Answer: $\boxed{66}$
```

---

## Задача #12: Последовательные проценты
- **Эталон:** `99` | **Ответ:** `99` | **Статус:** OK | **Токенов:** 85

```text
1. Discounted price after 25%: $120 \cdot (1 - 0.25) = $120 \cdot 0.75 = $90$.
2. Tax on $90: $90 \cdot 0.10 = $9$.
3. Final price: $90 + 9 = $\boxed{99}$.
</think>
Answer: $\boxed{99}$
```

---

## Задача #13: Совместная работа труб
- **Эталон:** `4` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #14: Покупка со скидкой
- **Эталон:** `50` | **Ответ:** `50` | **Статус:** OK | **Токенов:** 83

```text
1. First item cost: $8 \cdot 3 = 24$.
2. Second item cost: $5 \cdot 7 = 35$.
3. Total before discount: $24 + 35 = 59$.
4. After coupon: $59 - 9 = 50$.
Therefore, the exact answer is $\boxed{50}$.
</think>
Answer: $\boxed{50}$
```

---

## Задача #15: Пропорция в классе
- **Эталон:** `16` | **Ответ:** `16` | **Статус:** OK | **Токенов:** 84

```text
1. Total parts: $3 + 5 = 8$.
2. Boys: $\frac{3}{8} \cdot 64 = 24$, girls: $\frac{5}{8} \cdot 64 = 40$.
3. Difference: $40 - 24 = 16$.
Therefore, the exact answer is $\boxed{16}$.
</think>
Answer: $\boxed{16}$
```

---

## Задача #16: Количество делителей
- **Эталон:** `12` | **Ответ:** `12` | **Статус:** OK | **Токенов:** 68

```text
1. Prime factorization: $72 = 2^3 \cdot 3^2$.
2. Number of divisors: $(3+1) \cdot (2+1) = 12$.
Therefore, the exact answer is $\boxed{12}$.
</think>
Answer: $\boxed{12}$
```

---

## Задача #17: Трёхзначные числа без повторений
- **Эталон:** `60` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #18: НОД и НОК
- **Эталон:** `78` | **Ответ:** `1080` | **Статус:** MISS | **Токенов:** 88

```text
1. $\gcd(84, 126) = 6$, times $126 \to 756$.
2. $\operatorname{lcm}(12, 18) = 18$, times $18 \to 324$.
3. $756 + 324 = 1080$.
Therefore, the exact answer is $\boxed{1080}$.
</think>
Answer: $\boxed{1080}$
```

---

## Задача #19: Сумма двузначных кратных 11
- **Эталон:** `495` | **Ответ:** `22` | **Статус:** MISS | **Токенов:** 126

```text
1. First integer: $q_1 = \lfloor 100/11 \rfloor = 9$.
2. Last integer: $q_2 = \lfloor 100/11 \rfloor = 8$.
3. Number of terms: $n = 8 - 9 + 1 = 2$.
4. Sum: $S_{11} = 11 \cdot (9 + (8 - 9)) / 2 = 11 \cdot 4 / 2 = 22$.
Therefore, the exact answer is $\boxed{22}$.
</think>
Answer: $\boxed{22}$
```

---

## Задача #20: Периметр и площадь треугольника
- **Эталон:** `90` | **Ответ:** `75` | **Статус:** MISS | **Токенов:** 69

```text
1. $P = 9 + 12 = 21$.
2. $A = \frac{9 \cdot 12}{2} = 54$.
3. $S = 21 + 54 = 75$.
Therefore, the exact answer is $\boxed{75}$.
</think>
Answer: $\boxed{75}$
```

---

## Задача #21: Движение со смещением старта
- **Эталон:** `6` | **Ответ:** `1` | **Статус:** MISS | **Токенов:** 1

```text
1
```

---

## Задача #22: Делители числа со степенью
- **Эталон:** `16` | **Ответ:** `4` | **Статус:** MISS | **Токенов:** 85

```text
1. Prime factorization: $30^3 = 2^{3} \cdot 3^{3}$.
2. Odd divisors: take half of each exponent: $\frac{3+1}{2} \cdot \frac{1+1}{2} = 4$.
Therefore, the exact answer is $\boxed{4}$.
</think>
Answer: $\boxed{4}$
```

---

## Задача #23: Палиндромы с ограничением
- **Эталон:** `5` | **Ответ:** `40` | **Статус:** MISS | **Токенов:** 367

```text
1. First digit: $1 \le d_1 \le 7$.
2. Case $d_1 = 1$: last digit $d_{11} = 1 - (7-1) = 1$.
3. Case $d_1 = 2$: last digit $d_{11} = 2 - (7-1) = 0$, so $d_{10} = 0$.
4. Case $d_1 = 3$: last digit $d_{11} = 3 - (7-2) = -3 \implies d_{10} = -3 \implies d_{9} = -3$.
5. Case $d_1 = 4$: last digit $d_{11} = 4 - (7-3) = -4 \implies d_{10} = -4 \implies d_{9} = -4$.
6. Case $d_1 = 5$: last digit $d_{11} = 5 - (7-2) = 0$, so $d_{10} = 0$.
7. Case $d_1 = 6$: last digit $d_{11} = 6 - (7-1) = 1$, so $d_{10} = 1$.
8. Case $d_1 = 7$: last digit $d_{11} = 7 - (0) = 7$, so $d_{9} = 7$.
9. Count: $7 - 0 + 1 + 1 + 0 + 1 + 1 + 0 + 1 + 1 + 0 + 1 + 1 + 0 + 1 + 1 + 0 + 1 + 1 + 0 +\dots$ up to 11 gives $\boxed{40}$.
</think>
Answer: $\boxed{40}$
```

---

## Задача #24: Алгебраическое разложение и перебор
- **Эталон:** `10` | **Ответ:** `23` | **Статус:** MISS | **Токенов:** 131

```text
1. Case 1 ($b = 1$): $n = a + 1 + a$ ranges from $2$ to $22$.
2. Case 2 ($b = 2$): $n = 2 + a + 2a$ ranges from $4$ to $24$.
3. Case 3 ($b \ge 3$): $n = a + b + ab$ ranges from $6$ to $36$.
4. Total: $24 - (2) + 1 = 23$.
Therefore, the exact answer is $\boxed{23}$.
</think>
Answer: $\boxed{23}$
```

---

## Задача #25: Арифметические прогрессии
- **Эталон:** `276` | **Ответ:** `-48` | **Статус:** MISS | **Токенов:** 239

```text
1. Case 1 ($d = 1$): Sequences start at $4, 5, \dots, 28$.
   - $n_1 = \frac{28 - 4}{1} + 1 = 26$, $n_2 = \frac{28 - 4}{1} + 1 = 25$.
   - Sum $S_{10} = 26 \cdot (25 - 26) + (25 - 4) = -260 + 21 = -239$.
2. Case 2 ($d = 2$): Sequences start at $8, 10, \dots, 28$.
   - $n_1 = \frac{28 - 8}{2} + 1 = 12$, $n_2 = \frac{28 - 8}{2} + 1 = 15$.
   - Sum $S_{10} = 12 \cdot (15 - 12) + (15 - 4) = 180 + 11 = 191$.
3. Total sum: $-239 + 191 = -48$.
Therefore, the exact answer is $\boxed{-48}$.
</think>
Answer: $\boxed{-48}$
```

---

