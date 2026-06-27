import numpy as np
import matplotlib.pyplot as plt

def Calcul_Proba_Risque_Neutre(r,a,b):
    #Vérification de la viabilité du marché
    if (r>a) and (r<b):
        p= (r-a)/(b-a)
        print("Modèle viable, p * =", p)
        return p
    else :
        raise ValueError("Le modèle n'est pas viable (Opportunité d'arbitrage).")

def Arbre_Action(S0,a,b,N):
    Price= np.zeros((N+1,N+1))       #Initialisation d'une matrice remplie de zéros
    for t in range(N+1):
        for j in range(t+1):
            Price[t,j] = S0 * ((1+b)**j)*((1+a)**(t-j))       #Application de la formule du modèle CRR avec les notations (a,b)
    return Price

def pricer_option_et_delta_retrograde(arbre_action,K,r,p,N,type_option):
    
    # Initialisation des grilles pour l'option (V) et la couverture (Delta)
    V= np.zeros((N+1,N+1))
    Delta= np.zeros((N+1,N+1))
    
    #Calcul du Payoff à l'échéance terminale t = N
    if type_option == "call":
        V[N,:]= np.maximum(0,arbre_action[N,:]-K)
    elif type_option == "put":
        V[N,:]= np.maximum(0,K-arbre_action[N,:])
    else:
        raise ValueError("Type d'option non reconnu.")
    
    #Remontée rétrograde du temps (de t = N-1 à 0)
    for t in range(N-1,-1,-1):
        for j in range(t+1):
            # Extraction des valeurs futures à l'instant t+1
            V_up= V[t+1,j+1]
            V_down= V[t+1,j]
            
            S_up= arbre_action[t+1,j+1]
            S_down= arbre_action[t+1,j]
            
            V[t,j]= (p*V_up+(1-p)*V_down)/(1+r)                 #Formule d'actualisation risque-neutre
            Delta[t,j]= (V_up-V_down)/(S_up-S_down)             #Formule du Delta de couverture dynamique
            
    return V, Delta

def Simulation_trajectoire_couverture(arbre_action,arbre_delta,p,N):
    
    #Simule un scénario de marché réel pas à pas. Il permet à l'épargnant de suivre l'ajustement de son portefeuille de réplication.
    trajectoire_action= []
    trajectoire_delta= []
    j= 0  #Position initiale dans l'arbre (0 hausse à t=0)
    for t in range(N):
        #Enregistrement des états actuels au temps t
        trajectoire_action.append(arbre_action[t,j])
        trajectoire_delta.append(arbre_delta[t,j])
        
        #Tirage aléatoire du comportement de l'action au pas suivant
        choix= np.random.choice([1,0], p=[p,1-p])                 #1 = Hausse (probabilité p*), 0 = Baisse (probabilité 1-p*)
        if choix == 1:
            j += 1  #L'indice des hausses augmente si le cours monte
            
    # Ajout de la valeur de l'action à la maturité terminale (le contrat prend fin)
    trajectoire_action.append(arbre_action[N,j])
    return trajectoire_action, trajectoire_delta



if __name__ == "__main__":
    np.random.seed(42)
    #Paramètres initiaux
    S0= 100          #Prix de départ de l'action
    K= 100           #Prix d'exercice de l'option (Strike)
    r= 0.05            #Taux sans risque
    a= -0.1            #Taux de baisse (d= 1+a= 0.9)
    b= 0.2             #Taux de hausse (u= 1+b= 1.2)
    N= 10              # 10 périodes
    type_option = "call"
    
    #Calcul de la probabilité risque-neutre
    p_etoile= Calcul_Proba_Risque_Neutre(r,a,b)
    
    #Construction de l'arbre du sous-jacent
    arbre_sous_jacent= Arbre_Action(S0,a,b,N)
    
    #Calcul rétrograde simultané du prix et du Delta
    arbre_option, arbre_delta= pricer_option_et_delta_retrograde(arbre_sous_jacent,K,r,p_etoile,N,type_option)
    
    print(f"--> Prix juste de la prime à t=0 : {arbre_option[0, 0]:.4f} EUR")
    print(f"--> Stratégie initiale : Acheter {arbre_delta[0, 0]:.4f} action à t=0 pour annuler le risque.")
    
    #Simulation d'un scénario de marché réel
    historique_action, historique_delta= Simulation_trajectoire_couverture(arbre_sous_jacent,arbre_delta,p_etoile,N)
    
    print("\n--- Suivi de la couverture sur la trajectoire simulée ---")
    for t in range(N):
        print(f"Instant t={t} | Cours Action : {historique_action[t]:.2f} EUR | Quantité de Delta à détenir : {historique_delta[t]:.4f}")
    print(f"Échéance  t={N} | Prix final de l'action : {historique_action[-1]:.2f} EUR")
    
    #Payoff final
    payoff = max(0, historique_action[-1]-K) if type_option == "call" else max(0, K-historique_action[-1])
    print(f"--> Gain final de l'option à l'échéance : {payoff:.2f} EUR")
    
    #Visualisation graphique
    print("\nAffichage des graphiques d'analyse")
    
    temps_action= np.arange(N+1)
    temps_delta= np.arange(N)
    
    #Création d'un espace de dessin avec 2 sous-graphiques alignés verticalement
    fig,(ax1,ax2)= plt.subplots(2,1,figsize=(10,8),sharex=True)
    
    #Graphique supérieur: Évolution du cours de l'action
    ax1.plot(temps_action,historique_action,marker='o',color='blue',linestyle='-',linewidth=2,label="Cours de l'action ($S_t$)")
    ax1.axhline(K,color='red',linestyle='--',alpha=0.7,label=f"Prix d'exercice K ({K})")
    ax1.set_title("Simulation d'une trajectoire de marché et Gestion du Risque (Delta-Hedging)",fontsize=13,fontweight='bold')
    ax1.set_ylabel("Prix de l'actif (EUR)",fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc="upper left")
    
    # Graphique inférieur: Évolution du Delta (Gestion du portefeuille par l'épargnant)
    # On utilise plt.step car le Delta reste constant entre deux dates de réajustement.
    ax2.step(temps_delta, historique_delta,where='mid',marker='s',color='green',linestyle='-',linewidth=2,label="Quantité d'actions (Delta $\phi_t$)")
    ax2.set_xlabel("Temps ($t$)", fontsize=11)
    ax2.set_ylabel("Delta $\phi_t$", fontsize=11)
    ax2.set_ylim(-0.1,1.1)  # Le Delta d'un Call est toujours compris entre 0 et 1
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc="upper left")
    
    plt.tight_layout()
    plt.show()