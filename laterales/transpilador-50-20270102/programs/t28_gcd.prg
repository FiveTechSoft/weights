FUNCTION Main()
   ? Gcd(48, 36), Gcd(17, 5)
RETURN NIL
FUNCTION Gcd(a, b)
   LOCAL x := a, y := b, t
   DO WHILE y != 0
      t := y
      y := Int(x % y)
      x := t
   ENDDO
RETURN x
