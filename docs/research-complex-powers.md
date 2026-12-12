# Complex power semantics in LMCAS

For a nonzero base, the principal power is $z^w=\exp(w\log z)$. The principal
logarithm uses $\log z=\log|z|+i\arg z$; its cut follows the negative real axis.
Integer powers are single-valued products and reciprocals, so they use binary
exponentiation. A rational exponent such as $1/3$ follows the principal branch:
$(-8+i0)^{1/3}=1+\sqrt{3}i$. See [DLMF §4.2(i), (iv)](https://dlmf.nist.gov/4.2)
and the [C11 `cpow` contract, §7.3.8.2](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf).

The two sides of the cut satisfy $\log(-a\pm i0)=\log a\pm i\pi$ for $a>0$;
signed imaginary zero selects the side. See [DLMF 4.2.7](https://dlmf.nist.gov/4.2.E7).
