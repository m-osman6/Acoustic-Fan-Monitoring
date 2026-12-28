
// 3-Speed Fan + 3 LEDs + L293D 

// Buttons
const int button1 = 2;
const int button2 = 3;
const int button3 = 4;

// L293D motor driver
const int ENA = 9;
const int IN1 = 7;
const int IN2 = 8;

// LEDs
const int redLED = 10;
const int yellowLED = 11;
const int blueLED = 12;

// PWM speed settings
const int LOW_SPEED = 100;
const int MED_SPEED = 180;
const int HIGH_SPEED = 255;

int fanSpeed = 0;

void setup() {
  pinMode(button1, INPUT_PULLUP);
  pinMode(button2, INPUT_PULLUP);
  pinMode(button3, INPUT_PULLUP);

  digitalWrite(ENA, LOW);
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);

  pinMode(redLED, OUTPUT);
  pinMode(yellowLED, OUTPUT);
  pinMode(blueLED, OUTPUT);

  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);

  // Fan and LEDs OFF at startup
  analogWrite(ENA, 0);
  digitalWrite(redLED, LOW);
  digitalWrite(yellowLED, LOW);
  digitalWrite(blueLED, LOW);
}

void loop() {
  int newSpeed = fanSpeed;

  if (digitalRead(button1) == LOW) {
    newSpeed = LOW_SPEED;
  }
  else if (digitalRead(button2) == LOW) {
    newSpeed = MED_SPEED;
  }
  else if (digitalRead(button3) == LOW) {
    newSpeed = HIGH_SPEED;
  }

  if (newSpeed != fanSpeed) {

    // Turn motor and LEDs OFF
    analogWrite(ENA, 0);

    digitalWrite(redLED, LOW);
    digitalWrite(yellowLED, LOW);
    digitalWrite(blueLED, LOW);

    // Wait only when changing from a running speed
    if (fanSpeed != 0) {
      delay(3000);
    }

    // Start at the selected speed
    fanSpeed = newSpeed;
    analogWrite(ENA, fanSpeed);
  }

  // Display current speed
  digitalWrite(redLED, fanSpeed == LOW_SPEED);
  digitalWrite(yellowLED, fanSpeed == MED_SPEED);
  digitalWrite(blueLED, fanSpeed == HIGH_SPEED);

  delay(50);
}
