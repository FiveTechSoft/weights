FUNCTION Main()
   LOCAL s := "murcielago", i, c := 0, ch
   FOR i := 1 TO Len(s)
      ch := SubStr(s, i, 1)
      IF ch == "a" .OR. ch == "e" .OR. ch == "i" .OR. ch == "o" .OR. ch == "u"
         c++
      ENDIF
   NEXT
   ? c
RETURN NIL
