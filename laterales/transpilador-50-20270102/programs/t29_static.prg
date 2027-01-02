FUNCTION Main()
   ? Counter(), Counter(), Counter()
RETURN NIL
FUNCTION Counter()
   STATIC n := 0
   n++
RETURN n
