#include <WiFi.h>
#include <WiFiUdp.h>
#include <ESP32Servo.h>

// Servo-Objekte initialisieren
Servo servo1; // Pan (Pin 18)
Servo servo2; // Tilt (Pin 19)

// Netzwerkeinstellungen für den Access Point
const char* apSSID = "ServoControl";
const char* apPassword = "12345678";
const unsigned int localUdpPort = 4210; 

WiFiUDP udp;
char incomingPacket[255]; 

// Aktuelle Winkel für Slew-Rate-Limiter
int current_pan = 90;
int current_tilt = 90;

// Sicherheits- und Belastungsgrenzen
const int MIN_ANGLE = 0;
const int MAX_ANGLE = 180;
const int MAX_ANGLE_STEP = 5; // Maximale Änderung pro Schritt (Glättung)

void setup() {
    Serial.begin(115200);
    delay(1000);
    Serial.println("\n--- Bootvorgang initialisiert ---");
    
    // 1. ESP32 Access Point aufspannen
    WiFi.softAP(apSSID, apPassword);
    Serial.printf("WLAN Name (SSID): %s\n", apSSID);
    Serial.print("ESP32 IP-Adresse: ");
    Serial.println(WiFi.softAPIP());
    
    // 2. Servos an Pins zuweisen
    servo1.attach(18);
    servo2.attach(19);
    
    // Servos auf die default 90-Grad-Mittelposition fahren
    servo1.write(current_pan);
    servo2.write(current_tilt);
    Serial.println("Servos erfolgreich kalibriert und zentriert (90°).");
    
    // 3. UDP-Server starten
    udp.begin(localUdpPort);
    Serial.printf("UDP-Server lauscht auf Port: %d\n", localUdpPort);
}

void loop() {
    // Prüfen, ob Datenpakete anstehen
    int packetSize = udp.parsePacket();
    if (packetSize) {
        int len = udp.read(incomingPacket, 255);
        if (len > 0) {
            incomingPacket[len] = 0; // String-Terminator setzen
        }
        
        int target_pan = 90;
        int target_tilt = 90;
        
        // Empfangene Daten parsen (Format: "winkel1,winkel2")
        if (sscanf(incomingPacket, "%d,%d", &target_pan, &target_tilt) == 2) {
            
            // 1. Absolute Grenzen erzwingen (Sicherheits-Limit)
            target_pan = constrain(target_pan, MIN_ANGLE, MAX_ANGLE);
            target_tilt = constrain(target_tilt, MIN_ANGLE, MAX_ANGLE);

            // 2. Änderungsrate begrenzen (Slew-Rate-Limiter gegen mechanische Schocks)
            if (target_pan > current_pan + MAX_ANGLE_STEP) target_pan = current_pan + MAX_ANGLE_STEP;
            else if (target_pan < current_pan - MAX_ANGLE_STEP) target_pan = current_pan - MAX_ANGLE_STEP;

            if (target_tilt > current_tilt + MAX_ANGLE_STEP) target_tilt = current_tilt + MAX_ANGLE_STEP;
            else if (target_tilt < current_tilt - MAX_ANGLE_STEP) target_tilt = current_tilt - MAX_ANGLE_STEP;

            // Ausgabe an den Seriellen Monitor zur Kontrolle
            Serial.printf("[UDP] Winkel empfangen -> Pan Soll: %d° (Ist: %d°) | Tilt Soll: %d° (Ist: %d°)\n", 
                          target_pan, current_pan, target_tilt, current_tilt);
            
            // Servos ansteuern
            current_pan = target_pan;
            current_tilt = target_tilt;
            servo1.write(current_pan);
            servo2.write(current_tilt);
        }
    }
}