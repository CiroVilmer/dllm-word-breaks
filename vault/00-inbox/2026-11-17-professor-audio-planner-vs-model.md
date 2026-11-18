---
type: map
status: draft
created: 2026-11-18
updated: 2026-11-18
author: ciro
written_by: claude-code
tags: [inbox, transcript, issue-27, planner-vs-model]
stage: 2
related: ["[[2026-11-18-ciro-issue27-planner-vs-model]]"]
---

# Audio del profesor, 2026-11-17: modelo vs planner

> Material crudo, sin revisar. Transcripción automática (faster-whisper `medium`, español, CPU, en la laptop de Ciro; el audio no salió de la máquina) de un audio de WhatsApp de unos 5 minutos que el profesor mandó el 2026-11-17 a la noche. No es una fuente curada: hay errores de transcripción. No se interpreta acá a propósito, para no sesgar la lectura.

## Glosario de errores probables de la transcripción

- "partilidad" → fertilidad (tokens por palabra).
- "FAS DLLM" → Fast-dLLM (v2).
- "un puente", "un cuen común" → Qwen (el modelo base de Fast-dLLM v2).
- "una R" → un AR (modelo autoregresivo).
- "bichito", "Luisito", "el Claude" → la sesión de Claude del profesor.
- "aderecear" → probablemente "address" (atacar, resolver).
- "Por nombre contra, decepcionamos" → frase no inteligible.
- "TP" → el trabajo práctico (el proyecto).

## Transcripción

```text
[   0.0-   4.5] Y hacemos un experimento más específico sobre este cosa en puntual.
[   4.5-   8.2] Lo que queremos ver es si es el modelo o es el planner,
[   8.2-  10.5] porque ya sabemos que son los de...
[  10.5-  11.6] De mínima es el modelo.
[  11.6-  13.8] Para empezar, el modelo seguro.
[  13.8-  16.9] Nosotros queremos saber si hay un efecto del plano.
[  16.9-  19.5] Y queremos aderecear ese efecto.
[  19.5-  22.9] Si hay un efecto del planner y nosotros lo adereceamos
[  22.9-  27.8] y sacamos 2% de puntitos más en la mayoría de los data sets,
[  27.8-  29.6] eso ya está perfecto.
[  29.6-  31.1] Pero perfecto.
[  31.1-  32.6] Pero bueno, necesitamos tener...
[  32.6-  35.1] Primero el test de hipótesis que nos diga...
[  35.1-  38.8] Piénsalo como un test de hipótesis o como un análisis estadístico,
[  38.8-  43.7] que les permita descomponer las causas, ¿no?
[  43.7-  46.7] Y ver cuánto impacto tiene cada uno.
[  46.7-  50.5] Pero vos querés saber cuánto es modelo y cuánto es planner.
[  50.5-  53.2] Bueno, cuando tengamos cuánto efecto tiene el planner,
[  53.2-  57.6] que me parece que es totalmente plausible sacar ese número,
[  57.6-  60.6] con una cosa estadística que te diga, tipo,
[  60.6-  62.5] sí, hay valor, no sé cuánto.
[  62.5-  64.8] Para un lado, para el otro.
[  64.8-  66.6] Cuando veamos que...
[  66.6-  67.6] O sea, hay dos posibilidades.
[  67.6-  70.0] Por nombre contra, decepcionamos si hay cero efecto.
[  70.0-  71.8] Y es tipo todo el modelo.
[  71.8-  76.2] O que ahí hay que hacer como una redirección del TP,
[  76.2-  79.6] pero bueno, igual lo vamos a poder hacer.
[  79.6-  83.5] Y en la otra nos da que el efecto es mayor que cero.
[  83.5-  85.6] Con él es mayor que, no sé, dos, tres puntos.
[  86.3-  90.9] Un mínimo umbral, que digamos es mayor que cero.
[  90.9-  96.1] Y ahí nos queremos ya empezar a mover en la parte de modificar el planner,
[  96.1- 101.7] habiendo confirmado que el planner juega un rol, ¿no?
[ 101.7- 104.6] Pero bueno, obviamente el modelo afecta.
[ 104.6- 111.6] Yo lo estuve viendo y el problema es que el modelo este,
[ 111.6- 115.0] el DLLM que está hecho a partir de un puente,
[ 115.0- 117.9] cuando lo fine tunean para hacer el DLLM,
[ 117.9- 119.6] lo fine tunean más en inglés.
[ 121.0- 123.9] Entonces esa es la hipótesis central, ¿no?
[ 123.9- 127.1] El tema es que eso no, como nosotros sabemos, no nos interesa.
[ 127.1- 129.4] Más allá de que funcione peor o mejor,
[ 129.4- 132.4] yo creo que hay una muy buena chance de que ustedes tengan razón
[ 132.4- 136.5] y que el tema de la partilidad afecte.
[ 138.1- 139.6] Y que el tipo haya un efecto de eso,
[ 139.6- 142.0] más allá de que el modelo sea peor o no.
[ 142.0- 147.0] Entonces a mí lo que me dice mi bichito es que,
[ 147.0- 151.0] bueno, en una parte de su repo de hecho ya dice que el paper original
[ 151.0- 157.2] tiene un modelo que lo agarran y lo hacen,
[ 157.2- 159.8] tipo lo fine tunean con el mismo dataset que el DLLM,
[ 159.8- 162.1] como para hacerse un baseline con el mismo fine tuning,
[ 162.1- 165.6] pero que no es DLLM, como para decir A plus, tú A plus.
[ 165.6- 170.9] O sea agarran un cuen común y lo fine tunean con la misma data que el DLLM
[ 170.9- 174.9] para no ser injustos, digamos, a los dos lo fine tunean, ¿entienden?
[ 174.9- 178.4] Ahora, el problema es que ese no está abierto, ese modelo.
[ 178.4- 181.4] El repo ustedes lo dicen, seguramente, a un momento que lo vio,
[ 181.4- 184.4] ustedes deben ser, pero tipo, en una parte del repo lo dicen,
[ 184.4- 186.4] porque esa sería la comparación adecuada,
[ 186.4- 188.6] pero que ese modelo no está.
[ 188.6- 192.7] Pero después estuve viendo y me hizo una sugerencia razonable,
[ 192.7- 195.8] que se lo voy a preguntar porque no me acuerdo bien qué modelo.
[ 195.8- 199.4] ¿Qué modelo para compararme dijiste?
[ 199.4- 204.6] Para comparar así y ver si realmente, si estamos comparando bien.
[ 204.6- 212.4] Sí, claro, me dice, usé el mismo FAS DLLM
[ 212.4- 216.0] decodificando de izquierda a derecha de a un token.
[ 216.0- 219.8] O sea, como una R pero con el FAS DLLM.
[ 219.8- 220.8] Ok.
[ 220.8- 221.9] ¿Se entiende?
[ 221.9- 223.8] Sí, sí, sí.
[ 223.8- 226.6] Bueno, ahí lo que me dice el Luisito, el Claude,
[ 226.6- 232.3] es que con eso vamos a poder separar
[ 232.3- 235.8] ¿cuánto es el modelo de cuánto es cosas?
[ 235.8- 239.6] O al menos hacer un test razonable.
[ 239.6- 241.7] Ok, perfecto.
[ 241.7- 245.2] Conté, fórmale que nosotros logramos al menos una evidencia.
[ 245.2- 248.5] Puede ser un test súper concreto que lo demuestra
[ 248.5- 253.4] o puede ser que sea un modelo razonable donde no es nada.
[ 253.4- 255.5] Decís, la verdad que me hubiera gustado tener este otro modelo,
[ 255.5- 257.2] pero lo estamos haciendo con este.
[ 257.2- 260.4] Y es una comparación razonable que agrega evidencia
[ 260.5- 262.2] que yo creo que el planner tiene.
[ 262.2- 264.9] El punto es, tenemos que sumar mínimo evidencia.
[ 264.9- 266.3] Una vez que tenemos la evidencia,
[ 266.3- 269.0] tenemos un experimento que agrega evidencia sólida
[ 269.0- 270.5] de que el planner tiene algo que ver.
[ 270.5- 276.7] Ya nos tiramos de lleno a probar cosas con el planner.
[ 276.7- 277.0] Ok.
[ 277.0- 278.3] No sé qué les parece.
[ 278.3- 281.2] Sí, sí, diez puntos.
[ 281.2- 283.6] Se va a faltar un experimentito ahí
[ 283.6- 285.8] para cerrar este tema
[ 285.8- 288.2] y después le metemos a lo del planner.
[ 288.3- 292.9] Y si da mal en serio, bueno, a ver qué redigir.
[ 292.9- 294.8] Ok, dale.
[ 294.8- 296.3] Sí, lo veo bien.
[ 296.3- 299.3] Vos lo que nos habías,
[ 299.3- 302.2] el último issue es de lo del planner.
[ 302.2- 304.4] Digamos, es ya para el experimento.
```
